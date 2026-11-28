"""字段（Field）与工作区台账（Ledger）。

Field 是引擎内部流动的窗口数据：一段全局坐标上的 float32 值 + 每格状态。
状态只有三级：有效 / 已确定 void / 未知。未知的细分因由不进 Field，
由调度层在交付报告中给出。

Ledger 负责兑现网络资料标明的工作区上限：模型从输入片读取得到的活跃数据、
统计准备量、卷积与采样临时量都在账；已交付结果和输入文件本身不计。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Extent, UNKNOWN, VALID, VOID

_STATUS_DTYPE = np.uint8
_VALUE_DTYPE = np.float32


class WorkspaceExceeded(RuntimeError):
    """分配会突破工作区上限时抛出。"""


@dataclass
class Field:
    extent: Extent
    data: np.ndarray            # (H, W, C) float32
    status: np.ndarray          # (H, W) uint8，取值 VALID/VOID/UNKNOWN
    grid_origin: tuple[float, float]
    resolution: tuple[float, float]
    full_shape: tuple[int, int] = (0, 0)  # 所属全图网格形状，供边缘延展

    @property
    def channels(self) -> int:
        return self.data.shape[2]

    def is_known_mask(self) -> np.ndarray:
        return self.status != UNKNOWN

    def valid_mask(self) -> np.ndarray:
        return self.status == VALID

    def void_mask(self) -> np.ndarray:
        return self.status == VOID

    def local_extent(self, global_extent: Extent) -> tuple[slice, slice]:
        """全局 extent（须包含在本字段内）转本地切片。"""
        if not self.extent.contains(global_extent):
            raise ValueError(
                f"窗口 {global_extent.as_list()} 超出字段 {self.extent.as_list()}"
            )
        return (
            slice(global_extent.r0 - self.extent.r0,
                  global_extent.r1 - self.extent.r0),
            slice(global_extent.c0 - self.extent.c0,
                  global_extent.c1 - self.extent.c0),
        )

    def window(self, global_extent: Extent) -> "Field":
        rs, cs = self.local_extent(global_extent)
        return Field(
            extent=global_extent,
            data=self.data[rs, cs, :],
            status=self.status[rs, cs],
            grid_origin=self.grid_origin,
            resolution=self.resolution,
        )

    def nbytes(self) -> int:
        return self.data.nbytes + self.status.nbytes


class Ledger:
    """工作区记账器：所有活跃中间量都通过它分配。"""

    def __init__(self, limit_bytes: int | None):
        self.limit_bytes = None if limit_bytes is None else int(limit_bytes)
        self.peak = 0
        self.current = 0
        self._live: dict[int, int] = {}

    def _check(self, extra: int) -> None:
        if self.limit_bytes is not None and self.current + extra > self.limit_bytes:
            raise WorkspaceExceeded(
                f"工作区需求 {self.current + extra} 字节超过上限 "
                f"{self.limit_bytes} 字节（当前占用 {self.current}）"
            )

    def alloc_field(self, extent: Extent, channels: int,
                    grid_origin: tuple[float, float],
                    resolution: tuple[float, float],
                    full_shape: tuple[int, int] | None = None) -> Field:
        h, w = extent.shape
        data = np.zeros((h, w, channels), dtype=_VALUE_DTYPE)
        status = np.full((h, w), VALID, dtype=_STATUS_DTYPE)
        size = data.nbytes + status.nbytes
        self._check(size)
        self._live[id(data)] = size
        self.current += size
        self.peak = max(self.peak, self.current)
        if full_shape is None:
            full_shape = (extent.r1 - extent.r0, extent.c1 - extent.c0)
        return Field(extent, data, status, grid_origin, resolution,
                     full_shape)

    def alloc_like(self, extent: Extent, template: Field) -> Field:
        return self.alloc_field(
            extent, template.channels, template.grid_origin,
            template.resolution, template.full_shape
        )

    def retain(self, field: Field) -> None:
        """登记一个外部已分配的 ndarray 视图（如测试注入的瓦片缓冲）。"""
        size = field.nbytes()
        self._check(size)
        key = id(field.data)
        if key in self._live:
            return
        self._live[key] = size
        self.current += size
        self.peak = max(self.peak, self.current)

    def release(self, field: Field) -> None:
        key = id(field.data)
        size = self._live.pop(key, None)
        if size is not None:
            self.current -= size

    def alloc_raw(self, shape: tuple[int, ...], dtype=np.float32) -> np.ndarray:
        arr = np.zeros(shape, dtype=dtype)
        size = arr.nbytes
        self._check(size)
        self._live[id(arr)] = size
        self.current += size
        self.peak = max(self.peak, self.current)
        return arr

    def release_raw(self, arr: np.ndarray) -> None:
        size = self._live.pop(id(arr), None)
        if size is not None:
            self.current -= size


def merge_status(a: int, b: int) -> int:
    """合流时的状态合并：任一未知则未知，否则任一 void 则 void。"""
    if a == UNKNOWN or b == UNKNOWN:
        return UNKNOWN
    if a == VOID or b == VOID:
        return VOID
    return VALID
