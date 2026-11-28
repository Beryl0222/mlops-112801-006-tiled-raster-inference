"""分块调度规划器。

包含四件事：
1. 依赖窗口推导：输出窗口沿 DAG 反推每个父节点需要的全局坐标范围，
   跨分辨率支路按整图原点、步幅相位及有效域判断；
2. 工作区估算：按"父字段逐个串行求值并在用完后释放"的最深依赖并发模型，
   把卷积/采样临时量一并计入；
3. 递归分块：估算超限就沿长轴对半，直到单块可行或退到单格；
4. 轻量状态传播：不跑数值，只用抽头/邻格几何传播 VALID/VOID/UNKNOWN 与
   未知因由，让值班端在不物化整层的前提下查清可交付性。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .field import Ledger, merge_status
from .geometry import (
    REASON_CONFLICT,
    REASON_STATS,
    REASON_TILE,
    Extent,
    Grid,
    UNKNOWN,
    VALID,
    VOID,
    conv_parent_extent,
    first_tap,
    resample_parent_extent,
)
from .network import Network, Node
from .raster import RasterStore

_PAD = np.uint8(9)


# ----------------------------------------------------------------------
# 依赖窗口
# ----------------------------------------------------------------------
def required_extent(network: Network, node_name: str,
                    out_extent: Extent) -> dict[str, Extent]:
    """返回该输出窗口依赖的每个节点（含 raster）所需全局 extent。"""
    needed: dict[str, Extent] = {}

    def visit(name: str, extent: Extent) -> None:
        if name in needed:
            needed[name] = needed[name].union(extent)
        else:
            needed[name] = extent
        if name == "raster":
            return
        node = network.node(name)
        if node.op in ("conv2d", "avg_pool"):
            parent = conv_parent_extent(node, extent)
            parent = _clip_grid(parent, network.node(node.sources[0]).grid
                                if node.sources[0] != "raster"
                                else network.raster_grid)
            visit(node.sources[0], parent)
        elif node.op == "resample":
            src_grid = (network.raster_grid if node.sources[0] == "raster"
                        else network.node(node.sources[0]).grid)
            parent = resample_parent_extent(src_grid, node.grid, extent)
            visit(node.sources[0], _clip_grid(parent, src_grid))
        elif node.op == "add":
            for src in node.sources:
                visit(src, extent)
        elif node.op == "gate":
            visit(node.sources[0], extent)
            # 均值是全图标量，不占空间窗口。
        elif node.op == "global_mean":
            src_grid = (network.raster_grid if node.sources[0] == "raster"
                        else network.node(node.sources[0]).grid)
            visit(node.sources[0], src_grid.extent)

    visit(node_name, out_extent)
    return needed


def _clip_grid(extent: Extent, grid: Grid) -> Extent:
    clipped = grid.extent.intersect(extent)
    if clipped.is_empty():
        # 至少保留一个合法下标，避免空窗口在后续几何里失效。
        raise ValueError("依赖窗口与来源有效域不相交")
    return clipped


def raster_footprint(network: Network, node_name: str,
                     out_extent: Extent) -> Extent:
    needed = required_extent(network, node_name, out_extent)
    return needed["raster"]


# ----------------------------------------------------------------------
# 工作区估算与分块
# ----------------------------------------------------------------------
def _field_bytes(extent: Extent, channels: int) -> int:
    h, w = extent.shape
    return h * w * channels * 4 + h * w  # float32 + uint8 状态


def _conv_temp_bytes(node: Node, parent_extent: Extent,
                     in_channels: int) -> int:
    pt, pb, pl, pr = node.params["padding"]
    padded = Extent(
        parent_extent.r0 - pt, parent_extent.r1 + pb,
        parent_extent.c0 - pl, parent_extent.c1 + pr,
    )
    h, w = padded.shape
    return h * w * in_channels * 4 + h * w


def estimate_peak(network: Network, node_name: str,
                  out_extent: Extent) -> int:
    """估算串行求值该窗口时的最深依赖并发占用（字节，偏保守）。"""
    needed = required_extent(network, node_name, out_extent)

    def node_bytes(name: str) -> int:
        extent = needed[name]
        if name == "raster":
            return _field_bytes(extent, network.raster_grid.channels)
        node = network.node(name)
        total = _field_bytes(extent, node.grid.channels)
        if node.op in ("conv2d", "avg_pool"):
            src = node.sources[0]
            src_ch = (network.raster_grid.channels if src == "raster"
                      else network.node(src).grid.channels)
            total += _conv_temp_bytes(node, needed[src], src_ch)
        return total

    memo: dict[str, int] = {}

    def peak(name: str) -> int:
        if name in memo:
            return memo[name]
        own = node_bytes(name)
        node = None if name == "raster" else network.node(name)
        if name == "raster":
            result = own
        elif node.op in ("conv2d", "avg_pool", "resample"):
            result = own + peak(node.sources[0])
        elif node.op == "add":
            # 两支串行：第一支保留输出，再算第二支。
            result = own + max(
                peak(node.sources[0]),
                node_bytes(node.sources[0]) + peak(node.sources[1]),
            )
        elif node.op == "gate":
            result = own + peak(node.sources[0])
        elif node.op == "global_mean":
            result = own + peak(node.sources[0])
        else:
            raise ValueError(f"未知算子 {node.op}")
        memo[name] = result
        return result

    return peak(node_name)


def plan_blocks(network: Network, node_name: str, window: Extent,
                budget: int | None) -> list[Extent]:
    """把输出窗口递归切成让估算峰值不超过预算的块。

    估算偏保守地乘上安全系数，覆盖执行器里输出与临时缓冲并存的瞬时占用，
    Ledger 仍作为硬上限兜底。
    """
    safety = 1.3
    if budget is None or estimate_peak(network, node_name, window) * safety <= budget:
        return [window]
    blocks: list[Extent] = []

    def recurse(extent: Extent) -> None:
        if estimate_peak(network, node_name, extent) * safety <= budget:
            blocks.append(extent)
            return
        try:
            first, second = extent.split_longest()
        except ValueError:
            # 单格仍超预算：交给 Ledger 在实际分配时硬失败。
            blocks.append(extent)
            return
        recurse(first)
        recurse(second)

    recurse(window)
    return blocks


def plan_stats_blocks(grid: Grid, budget: int | None,
                      channels: int) -> list[Extent]:
    """全图统计扫描块：账上同时只有一块栅格 + 标量累加器。"""
    accum = channels * 8
    if budget is None:
        return [grid.extent]
    blocks: list[Extent] = []

    def recurse(extent: Extent) -> None:
        if _field_bytes(extent, channels) + accum <= budget:
            blocks.append(extent)
            return
        try:
            first, second = extent.split_longest()
        except ValueError:
            blocks.append(extent)
            return
        recurse(first)
        recurse(second)

    recurse(grid.extent)
    return blocks


# ----------------------------------------------------------------------
# 轻量状态传播（不跑数值）
# ----------------------------------------------------------------------
@dataclass
class MaskResult:
    status: np.ndarray   # (H,W) uint8
    reason: np.ndarray   # (H,W) object，None 或 REASON_*
    extent: Extent


def _reason_priority(left: str | None, right: str | None) -> str | None:
    if left is None:
        return right
    if right is None:
        return left
    order = {REASON_STATS: 3, REASON_TILE: 2, REASON_CONFLICT: 1}
    return left if order[left] >= order[right] else right


class MaskEvaluator:
    """对输出窗口做仅状态的依赖求值。"""

    def __init__(self, network: Network, store: RasterStore,
                 stats_known: bool):
        self.network = network
        self.store = store
        self.stats_known = stats_known
        self._memo: dict[tuple[str, Extent], MaskResult] = {}

    def evaluate(self, node_name: str, extent: Extent) -> MaskResult:
        key = (node_name, extent)
        if key in self._memo:
            return self._memo[key]
        if node_name == "raster":
            result = self._eval_raster(extent)
        else:
            node = self.network.node(node_name)
            result = self._dispatch(node, extent)
        self._memo[key] = result
        return result

    def _eval_raster(self, extent: Extent) -> MaskResult:
        h, w = extent.shape
        status = np.empty((h, w), dtype=np.uint8)
        reason = np.full((h, w), None, dtype=object)
        for i, r in enumerate(range(extent.r0, extent.r1)):
            for j, c in enumerate(range(extent.c0, extent.c1)):
                st = self.store.cell_status(r, c)
                status[i, j] = st
                if st == UNKNOWN:
                    reason[i, j] = self.store.cell_reason(r, c)
        return MaskResult(status, reason, extent)

    def _dispatch(self, node: Node, extent: Extent) -> MaskResult:
        if node.op in ("conv2d", "avg_pool"):
            return self._eval_tap(node, extent)
        if node.op == "resample":
            return self._eval_resample(node, extent)
        if node.op == "add":
            return self._eval_add(node, extent)
        if node.op == "gate":
            return self._eval_gate(node, extent)
        if node.op == "global_mean":
            return self._eval_global_mean(node, extent)
        raise ValueError(f"未知算子 {node.op}")

    def _parent_extent(self, node: Node, extent: Extent,
                       src: str) -> Extent:
        # 仅卷积/池化使用；resample 的边缘延展裁剪在 _eval_resample 内处理。
        src_grid = (self.network.raster_grid if src == "raster"
                    else self.network.node(src).grid)
        return _clip_grid(conv_parent_extent(node, extent), src_grid)

    def _eval_tap(self, node: Node, extent: Extent) -> MaskResult:
        src = node.sources[0]
        parent_extent = self._parent_extent(node, extent, src)
        parent = self.evaluate(src, parent_extent)
        kh, kw, dh, dw, sh, sw, ph, pw, pt, pl = _tap_geom(node)
        h, w = extent.shape
        status = np.empty((h, w), dtype=np.uint8)
        reason = np.full((h, w), None, dtype=object)
        for i, r in enumerate(range(extent.r0, extent.r1)):
            r_start = first_tap(r, sh, pt, ph)
            for j, c in enumerate(range(extent.c0, extent.c1)):
                c_start = first_tap(c, sw, pl, pw)
                saw_real = False
                unknown = False
                cell_reason: str | None = None
                for ar in range(kh):
                    gr = r_start + ar * dh
                    for ac in range(kw):
                        gc = c_start + ac * dw
                        tap = self._tap_status(parent, node, src, gr, gc)
                        if tap is None:
                            continue  # 真实网格外的填充抽头
                        saw_real = True
                        tap_status, tap_reason = tap
                        if tap_status == UNKNOWN:
                            unknown = True
                            cell_reason = _reason_priority(cell_reason,
                                                           tap_reason)
                        # VOID 抽头按 void_fill 作为已知，不传播成输出 VOID。
                if not saw_real:
                    status[i, j] = VOID
                elif unknown:
                    status[i, j] = UNKNOWN
                    reason[i, j] = cell_reason
                else:
                    status[i, j] = VALID
        return MaskResult(status, reason, extent)

    def _tap_status(self, parent: MaskResult, node: Node, src: str,
                    gr: int, gc: int) -> tuple[int, str | None] | None:
        src_grid = (self.network.raster_grid if src == "raster"
                    else self.network.node(src).grid)
        if not src_grid.extent.contains_cell(gr, gc):
            return None
        lr, lc = gr - parent.extent.r0, gc - parent.extent.c0
        return int(parent.status[lr, lc]), parent.reason[lr, lc]

    def _eval_resample(self, node: Node, extent: Extent) -> MaskResult:
        src = node.sources[0]
        src_grid = (self.network.raster_grid if src == "raster"
                    else self.network.node(src).grid)
        wanted = resample_parent_extent(src_grid, node.grid, extent)
        # 越界角点交给边缘延展（clamp），父字段只需真实边界内的来源格。
        parent_extent = src_grid.extent.intersect(wanted)
        if parent_extent.is_empty():
            parent_extent = Extent(0, 1, 0, 1)
        parent = self.evaluate(src, parent_extent)
        gh, gw = src_grid.shape
        h, w = extent.shape
        status = np.empty((h, w), dtype=np.uint8)
        reason = np.full((h, w), None, dtype=object)
        for i, r in enumerate(range(extent.r0, extent.r1)):
            for j, c in enumerate(range(extent.c0, extent.c1)):
                wr = (node.grid.origin[0]
                      + r * node.grid.resolution[0])
                wc = (node.grid.origin[1]
                      + c * node.grid.resolution[1])
                pr = (wr - src_grid.origin[0]) / src_grid.resolution[0]
                pc = (wc - src_grid.origin[1]) / src_grid.resolution[1]
                r0i, c0i = int(np.floor(pr)), int(np.floor(pc))
                fr, fc = pr - r0i, pc - c0i
                corners = (
                    (r0i,     c0i,     (1 - fr) * (1 - fc)),
                    (r0i,     c0i + 1, (1 - fr) * fc),
                    (r0i + 1, c0i,     fr * (1 - fc)),
                    (r0i + 1, c0i + 1, fr * fc),
                )
                merged = VALID
                cell_reason: str | None = None
                saw_valid_or_void = False
                for gr, gc, weight in corners:
                    if weight <= 0.0:
                        continue
                    # 真实网格边界做边缘延展。
                    cr = min(max(gr, 0), gh - 1)
                    cc = min(max(gc, 0), gw - 1)
                    if not parent.extent.contains_cell(cr, cc):
                        # 父字段按真实边界裁剪后仍缺：是缺片未知，而非越界。
                        merged = UNKNOWN
                        cell_reason = _reason_priority(cell_reason,
                                                       REASON_TILE)
                        continue
                    lr, lc = cr - parent.extent.r0, cc - parent.extent.c0
                    tap_status = int(parent.status[lr, lc])
                    saw_valid_or_void = True
                    merged = merge_status(merged, tap_status)
                    if parent.reason[lr, lc] is not None:
                        cell_reason = _reason_priority(
                            cell_reason, parent.reason[lr, lc])
                if not saw_valid_or_void and merged == VALID:
                    status[i, j] = VOID
                else:
                    status[i, j] = merged
                    reason[i, j] = cell_reason if merged == UNKNOWN else None
        return MaskResult(status, reason, extent)

    def _eval_add(self, node: Node, extent: Extent) -> MaskResult:
        a = self.evaluate(node.sources[0], extent)
        b = self.evaluate(node.sources[1], extent)
        h, w = extent.shape
        status = np.empty((h, w), dtype=np.uint8)
        reason = np.full((h, w), None, dtype=object)
        for i in range(h):
            for j in range(w):
                status[i, j] = merge_status(int(a.status[i, j]),
                                            int(b.status[i, j]))
                reason[i, j] = _reason_priority(a.reason[i, j],
                                                b.reason[i, j])
        return MaskResult(status, reason, extent)

    def _eval_gate(self, node: Node, extent: Extent) -> MaskResult:
        feat = self.evaluate(node.sources[0], extent)
        h, w = extent.shape
        status = feat.status.copy()
        reason = feat.reason.copy()
        if not self.stats_known:
            # 局部感受野够用也不够：门控后结果必须等真正的统计值。
            status[:] = UNKNOWN
            for i in range(h):
                for j in range(w):
                    reason[i, j] = _reason_priority(reason[i, j],
                                                    REASON_STATS)
        return MaskResult(status, reason, extent)

    def _eval_global_mean(self, node: Node, extent: Extent) -> MaskResult:
        # 统计量是全图标量：任何未知输入格都使它不可确定。
        src_grid = (self.network.raster_grid if node.sources[0] == "raster"
                    else self.network.node(node.sources[0]).grid)
        parent = self.evaluate(node.sources[0], src_grid.extent)
        known = not np.any(parent.status == UNKNOWN)
        h, w = extent.shape
        status = np.full((h, w), VALID if known else UNKNOWN, dtype=np.uint8)
        reason = np.full((h, w), None, dtype=object)
        if not known:
            reason[:] = REASON_STATS
        return MaskResult(status, reason, extent)


def _tap_geom(node: Node) -> tuple[int, int, int, int, int, int,
                                   int, int, int, int]:
    if node.op == "avg_pool":
        kh, kw = node.params["size"]
        dh, dw = node.params["dilation"]
    else:
        kh, kw = node.kernel.shape[1:3]
        dh, dw = node.params["dilation"]
    sh, sw = node.params["stride"]
    ph, pw = node.params["phase"]
    pt, _, pl, _ = node.params["padding"]
    return kh, kw, dh, dw, sh, sw, ph, pw, pt, pl
