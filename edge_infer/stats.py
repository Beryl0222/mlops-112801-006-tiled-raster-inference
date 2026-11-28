"""全图统计（global_mean）的流式准备。

规则（交换约定）：
* global_mean 只取有效格（VALID），按通道计数；void 与有效格之外的格不计；
* 重叠格以相同逻辑格消费一次（RasterStore 已完成一致性/冲突判定）；
* 真实无数据(void)是确定信息，不影响统计可确定性；缺片与冲突使统计不能确定；
* 无有效全图数据时门控不可用（本实现返回 known=False 且 counts 全 0）。

准备过程本身受工作区预算约束：按分块规划器给出的块逐块扫描，
账面上同一时刻只有一块活跃栅格 + 标量累加器。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .field import Ledger
from .geometry import Extent, UNKNOWN, VALID
from .raster import RasterStore


@dataclass
class StatsSnapshot:
    known: bool
    means: np.ndarray | None          # (C,) float64，known 为真时有效
    valid_counts: np.ndarray          # (C,) int64
    void_count: int
    unknown_count: int
    store_generation: int
    pending_tiles: tuple[str, ...]
    reasons: dict[str, int]

    def signature(self) -> tuple:
        """用于判断两次统计是否同口径同数值。"""
        if not self.known:
            return (False, self.store_generation, self.pending_tiles)
        return (
            True,
            self.store_generation,
            tuple(int(v) for v in self.valid_counts),
            tuple(round(float(v), 9) for v in self.means),
        )


def prepare_global_mean(store: RasterStore, blocks: list[Extent],
                        ledger: Ledger) -> StatsSnapshot:
    """按给定分块流式扫描全图，计算每通道有效均值。"""
    channels = store.grid.channels
    sums = ledger.alloc_raw((channels,), dtype=np.float64)
    counts = np.zeros(channels, dtype=np.int64)
    void_count = 0
    unknown_count = 0
    try:
        for block in blocks:
            field = store.read_block(block, ledger)
            try:
                valid = field.valid_mask()
                void = field.void_mask()
                unk = field.status == UNKNOWN
                unknown_count += int(np.count_nonzero(unk))
                void_count += int(np.count_nonzero(void))
                if np.any(valid):
                    sums += field.data[valid, :].sum(axis=0, dtype=np.float64)
                    counts += valid.sum(axis=(0, 1))
            finally:
                ledger.release(field)
    finally:
        ledger.release_raw(sums)

    known = unknown_count == 0
    means = None
    if known and np.all(counts > 0):
        means = sums / counts
    reasons: dict[str, int] = {}
    if not known:
        reasons = store.unknown_reason_summary()
    return StatsSnapshot(
        known=known and bool(np.all(counts > 0)),
        means=means,
        valid_counts=counts,
        void_count=void_count,
        unknown_count=unknown_count,
        store_generation=store.generation,
        pending_tiles=tuple(store.pending_tiles()),
        reasons=reasons,
    )
