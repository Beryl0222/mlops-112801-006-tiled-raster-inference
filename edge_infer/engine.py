"""边缘推理会话：可被边缘推理进程重复调用的分块算子执行能力。

每次请求只物化输出窗口真正依赖的中间量；多个互不相同的输出窗互不共享
请求内缓冲，因此不会为了一个窗口物化所有层的整幅影像。

工作区：每次请求独立 Ledger，硬上限来自网络资料 load.workspace_bytes；
全图统计准备过程在同一预算下分块流式完成，峰值单独留痕。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .field import Field, Ledger
from .geometry import (
    REASON_CONFLICT,
    REASON_STATS,
    REASON_TILE,
    Extent,
    UNKNOWN,
    VALID,
    VOID,
    conv_parent_extent,
    resample_parent_extent,
)
from .network import Network, Node
from .ops import (
    run_add,
    run_avg_pool,
    run_conv,
    run_gate,
    run_resample,
)
from .planner import (
    MaskEvaluator,
    MaskResult,
    _clip_grid,
    plan_blocks,
    plan_stats_blocks,
    raster_footprint,
)
from .raster import RasterStore
from .stats import StatsSnapshot, prepare_global_mean

_TOL = {"atol": 1e-6, "rtol": 1e-6}


@dataclass
class Delivery:
    """一次窗口请求的交付物，字段命名面向后处理直接消费。"""

    output: str
    extent: Extent
    data: np.ndarray                  # (H,W,C) float32，不可交付格为 0
    status: np.ndarray                # (H,W) uint8
    reason: np.ndarray                # (H,W) object，未知格的因由
    grid_origin: tuple[float, float]
    resolution: tuple[float, float]
    channels: int
    deliverable: bool                 # 全窗均可交付（无 UNKNOWN）
    deliverable_extent: list[list[int]]
    stats: StatsSnapshot | None
    stats_signature: tuple | None
    raster_footprint: Extent
    store_generation: int
    pending_tiles: tuple[str, ...]
    workspace_peak_bytes: int
    workspace_limit_bytes: int | None
    block_count: int

    def grid_points_world(self) -> np.ndarray:
        """后处理可查清每个输出格点的世界坐标，形状 (H,W,2) 行/列。"""
        h, w = self.extent.shape
        rr = np.arange(self.extent.r0, self.extent.r1)
        cc = np.arange(self.extent.c0, self.extent.c1)
        rows, cols = np.meshgrid(rr, cc, indexing="ij")
        wr = self.grid_origin[0] + rows * self.resolution[0]
        wc = self.grid_origin[1] + cols * self.resolution[1]
        return np.stack([wr, wc], axis=-1)

    def reusable(self) -> bool:
        """该交付窗口当前是否仍可继续使用（见 Session.can_continue）。"""
        return self.deliverable


class Session:
    """持有网络、栅格存储与工作区预算的长生命周期会话。"""

    def __init__(self, network: Network, store: RasterStore,
                 workspace_bytes: int | None):
        self.network = network
        self.store = store
        self.workspace_bytes = workspace_bytes
        self._stats: StatsSnapshot | None = None
        self._stats_peak = 0
        self._stats_dirty = any(
            n.op == "global_mean" for n in network.nodes.values()
        )
        self._deliveries: list[Delivery] = []
        self._needs_stats: dict[str, bool] = {}

    def _depends_on_stats(self, output: str) -> bool:
        """该输出的依赖闭包是否经过 global_mean（即是否含门控）。"""
        if output in self._needs_stats:
            return self._needs_stats[output]
        seen: set[str] = set()

        def walk(name: str) -> bool:
            if name in seen:
                return False
            seen.add(name)
            if name == "raster":
                return False
            node = self.network.node(name)
            if node.op == "global_mean":
                return True
            return any(walk(src) for src in node.sources)

        result = walk(output)
        self._needs_stats[output] = result
        return result

    # ------------------------------------------------------------------
    # 全图统计
    # ------------------------------------------------------------------
    def _ensure_stats(self, ledger: Ledger,
                      required: bool) -> StatsSnapshot | None:
        if not required:
            return None
        stale = (
            self._stats is None
            or self._stats_dirty
            or self._stats.store_generation != self.store.generation
        )
        if not stale:
            return self._stats
        blocks = plan_stats_blocks(
            self.store.grid, self.workspace_bytes, self.store.grid.channels
        )
        snapshot = prepare_global_mean(self.store, blocks, ledger)
        self._stats_peak = max(self._stats_peak, ledger.peak)
        self._stats = snapshot
        self._stats_dirty = False
        return snapshot

    def stats(self) -> StatsSnapshot | None:
        """当前统计快照（可能 known=False）；不触发计算。"""
        return self._stats

    # ------------------------------------------------------------------
    # 窗口请求
    # ------------------------------------------------------------------
    def request(self, output: str, extent: list[int] | Extent) -> Delivery:
        node = self.network.node(output)
        extent = extent if isinstance(extent, Extent) else Extent.of(extent)
        if not node.grid.extent.contains(extent):
            raise ValueError(
                f"请求窗口 {extent.as_list()} 超出 {output} 有效域 "
                f"{node.grid.extent.as_list()}"
            )
        ledger = Ledger(self.workspace_bytes)
        stats = self._ensure_stats(
            ledger, self._depends_on_stats(output)
        )
        stats_known = bool(stats and stats.known)

        mask_eval = MaskEvaluator(self.network, self.store, stats_known)
        mask = mask_eval.evaluate(output, extent)
        blocks = plan_blocks(self.network, output, extent,
                             self.workspace_bytes)
        out = ledger.alloc_field(extent, node.grid.channels,
                                 node.grid.origin, node.grid.resolution,
                                 node.grid.shape)
        for block in blocks:
            block_field = self._compute(output, block, ledger, stats)
            self._paste(out, block_field)
            ledger.release(block_field)

        delivery = Delivery(
            output=output,
            extent=extent,
            data=out.data.copy(),          # 脱离工作区，交付物不计预算
            status=out.status.copy(),
            reason=mask.reason.copy(),
            grid_origin=node.grid.origin,
            resolution=node.grid.resolution,
            channels=node.grid.channels,
            deliverable=bool(np.all(out.status != UNKNOWN)),
            deliverable_extent=self._known_runs(out.status, extent),
            stats=stats,
            stats_signature=stats.signature() if stats else None,
            raster_footprint=raster_footprint(self.network, output, extent),
            store_generation=self.store.generation,
            pending_tiles=tuple(self.store.pending_tiles()),
            workspace_peak_bytes=max(ledger.peak, self._stats_peak),
            workspace_limit_bytes=self.workspace_bytes,
            block_count=len(blocks),
        )
        ledger.release(out)
        self._deliveries.append(delivery)
        return delivery

    def _paste(self, target: Field, piece: Field) -> None:
        rs, cs = target.local_extent(piece.extent)
        target.data[rs, cs, :] = piece.data
        target.status[rs, cs] = piece.status

    # ------------------------------------------------------------------
    # 递归求值
    # ------------------------------------------------------------------
    def _compute(self, name: str, extent: Extent, ledger: Ledger,
                 stats: StatsSnapshot | None) -> Field:
        if name == "raster":
            return self.store.read_block(extent, ledger)
        node = self.network.node(name)
        if node.op in ("conv2d", "avg_pool"):
            return self._compute_tap(node, extent, ledger, stats)
        if node.op == "resample":
            return self._compute_resample(node, extent, ledger, stats)
        if node.op == "add":
            return self._compute_add(node, extent, ledger, stats)
        if node.op == "gate":
            return self._compute_gate(node, extent, ledger, stats)
        if node.op == "global_mean":
            raise ValueError("global_mean 经统计缓存参与门控，不产出窗口")
        raise ValueError(f"未知算子 {node.op}")

    def _compute_tap(self, node: Node, extent: Extent, ledger: Ledger,
                     stats) -> Field:
        src = node.sources[0]
        src_grid = (self.network.raster_grid if src == "raster"
                    else self.network.node(src).grid)
        parent_extent = _clip_grid(conv_parent_extent(node, extent), src_grid)
        parent = self._compute(src, parent_extent, ledger, stats)
        try:
            if node.op == "conv2d":
                return run_conv(node, parent, extent, ledger)
            return run_avg_pool(node, parent, extent, ledger)
        finally:
            ledger.release(parent)

    def _compute_resample(self, node: Node, extent: Extent,
                          ledger: Ledger, stats) -> Field:
        src = node.sources[0]
        src_grid = (self.network.raster_grid if src == "raster"
                    else self.network.node(src).grid)
        wanted = resample_parent_extent(src_grid, node.grid, extent)
        # 越界角点交给边缘延展（clamp），父字段只需真实边界内的来源格。
        parent_extent = src_grid.extent.intersect(wanted)
        if parent_extent.is_empty():
            parent_extent = Extent(0, 1, 0, 1)
        parent = self._compute(src, parent_extent, ledger, stats)
        try:
            return run_resample(node, parent, extent, ledger)
        finally:
            ledger.release(parent)

    def _compute_add(self, node: Node, extent: Extent, ledger: Ledger,
                     stats) -> Field:
        # 两支串行：第一支保留，第二支配齐后合流再释放。
        first = self._compute(node.sources[0], extent, ledger, stats)
        second = self._compute(node.sources[1], extent, ledger, stats)
        try:
            return run_add(node, first, second, extent, ledger)
        finally:
            ledger.release(first)
            ledger.release(second)

    def _compute_gate(self, node: Node, extent: Extent, ledger: Ledger,
                      stats: StatsSnapshot | None) -> Field:
        feat = self._compute(node.sources[0], extent, ledger, stats)
        try:
            mean_known = bool(stats and stats.known)
            means = stats.means if mean_known else np.zeros(
                feat.channels, dtype=np.float64
            )
            if mean_known and means.shape[0] == 1 and feat.channels != 1:
                means = np.repeat(means, feat.channels)
            return run_gate(node, feat, means, mean_known, extent, ledger)
        finally:
            ledger.release(feat)

    # ------------------------------------------------------------------
    # 可交付性查询与复用
    # ------------------------------------------------------------------
    def inspect(self, output: str, extent: list[int] | Extent) -> MaskResult:
        """不跑数值，返回状态与因由网格。"""
        extent = extent if isinstance(extent, Extent) else Extent.of(extent)
        stats_known = bool(self._stats and self._stats.known)
        return MaskEvaluator(self.network, self.store,
                             stats_known).evaluate(output, extent)

    def independent_tiles(self, output: str,
                          extent: list[int] | Extent) -> list[str]:
        """该输出窗口依赖的瓦片集合。"""
        extent = extent if isinstance(extent, Extent) else Extent.of(extent)
        footprint = raster_footprint(self.network, output, extent)
        return sorted(self.store.tiles_touching(footprint))

    def outputs_independent_of(self, tile_name: str, requests: list[
            tuple[str, list[int]]]) -> list[int]:
        """给定一批请求，返回不依赖某张尚未就绪瓦片的请求下标。"""
        tile_extent = self.store._tiles[tile_name].extent
        answer = []
        for idx, (output, extent) in enumerate(requests):
            footprint = raster_footprint(
                self.network, output, Extent.of(extent)
            )
            if footprint.intersect(tile_extent).is_empty():
                answer.append(idx)
        return answer

    def note_arrival(self, *names: str) -> dict:
        """通知新瓦片到达；返回旧交付物的失效判定与统计变化。"""
        old_stats_sig = (
            self._stats.signature() if self._stats is not None else None
        )
        self.store.arrive(*names)
        self._stats_dirty = True
        stale: list[int] = []
        for idx, delivery in enumerate(self._deliveries):
            if not self._delivery_still_valid(delivery):
                stale.append(idx)
        return {
            "arrived": list(names),
            "store_generation": self.store.generation,
            "stale_delivery_indices": stale,
            "old_stats_signature": old_stats_sig,
        }

    def can_continue(self, delivery: Delivery) -> dict:
        """后处理判断一份既有交付当前能否继续使用。"""
        valid = self._delivery_still_valid(delivery)
        reasons: list[str] = []
        if not valid:
            if delivery.output in self._gated_outputs():
                stats_now = self._stats
                if stats_now is None or not stats_now.known:
                    reasons.append(REASON_STATS)
                elif (delivery.stats_signature is not None
                      and stats_now.signature() != delivery.stats_signature):
                    reasons.append("stats_changed")
            footprint = delivery.raster_footprint
            pending = self.store.pending_tiles_touching(footprint)
            if pending:
                reasons.append(REASON_TILE)
            # 冲突格检查。
            mask = self.inspect(delivery.output, delivery.extent)
            if np.any(mask.reason == REASON_CONFLICT):
                reasons.append(REASON_CONFLICT)
        return {
            "reusable": valid,
            "reasons": sorted(set(reasons)),
            "current_generation": self.store.generation,
            "delivery_generation": delivery.store_generation,
        }

    def _gated_outputs(self) -> set[str]:
        return {
            name for name, node in self.network.nodes.items()
            if node.op == "gate"
        }

    def _delivery_still_valid(self, delivery: Delivery) -> bool:
        if not delivery.deliverable:
            return False
        footprint = delivery.raster_footprint
        # 交付之后新到达、且落在感受野足迹内的瓦片会让旧结果不能直接沿用。
        arrived_now = self.store.arrived_tiles()
        for name, tile in self.store._tiles.items():
            if (name in arrived_now
                    and name in delivery.pending_tiles
                    and not tile.extent.intersect(footprint).is_empty()):
                return False
        if delivery.output in self._gated_outputs():
            stats_now = self._stats
            if stats_now is None or not stats_now.known:
                return False
            if (delivery.stats_signature is not None
                    and stats_now.signature() != delivery.stats_signature):
                return False
        return True

    def _known_runs(self, status: np.ndarray,
                    extent: Extent) -> list[list[int]]:
        """把已知（VALID/VOID）格点归纳为若干矩形 extent，便于继续使用。"""
        known = status != UNKNOWN
        if not np.any(known):
            return []
        runs: list[list[int]] = []
        covered = np.zeros_like(known, dtype=bool)
        h, w = known.shape
        for i in range(h):
            j = 0
            while j < w:
                if known[i, j] and not covered[i, j]:
                    j1 = j
                    while j1 < w and known[i, j1] and not covered[i, j1]:
                        j1 += 1
                    i1 = i
                    while i1 < h and np.all(
                            known[i1, j:j1] & ~covered[i1, j:j1]):
                        i1 += 1
                    runs.append([
                        extent.r0 + i, extent.r0 + i1,
                        extent.c0 + j, extent.c0 + j1,
                    ])
                    covered[i:i1, j:j1] = True
                    j = j1
                else:
                    j += 1
        return runs

    def deliveries(self) -> list[Delivery]:
        return list(self._deliveries)
