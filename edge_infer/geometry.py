"""全局像素栅格上的坐标约定。

所有 extent 均为 ``[行起, 行止, 列起, 列止]`` 的半开区间，空间下标从 0 开始，
通道在最后。像素中心世界坐标为 ``origin + index * resolution``。

本模块只做整数格网几何，不涉及任何数值计算，因此 conv / pool / resample /
add 的坐标对齐规则都集中在这里，供执行引擎、调度器和参考实现共用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

# 状态位：Field 上每个格点的确定性等级。
VALID = 0          # 值已确定
VOID = 1           # 已确定无效（真实无数据）
UNKNOWN = 2        # 尚不能确定（缺片、冲突等）

# UNKNOWN 的细分因由，放在交付报告里。
REASON_TILE = "waiting_tile"        # 落在尚未就绪的瓦片上
REASON_CONFLICT = "conflict"        # 重叠片内容冲突
REASON_STATS = "waiting_stats"      # 依赖的全图统计尚不能确定
REASON_BUDGET = "workspace_budget"  # 工作区不足，当前无法调度


@dataclass(frozen=True)
class Extent:
    """半开矩形 [r0, r1) x [c0, c1)。"""

    r0: int
    r1: int
    c0: int
    c1: int

    @classmethod
    def of(cls, seq: Sequence[int]) -> "Extent":
        r0, r1, c0, c1 = (int(v) for v in seq)
        if r1 < r0 or c1 < c0:
            raise ValueError(f"非法 extent: {seq!r}")
        return cls(r0, r1, c0, c1)

    def as_list(self) -> list[int]:
        return [self.r0, self.r1, self.c0, self.c1]

    @property
    def shape(self) -> tuple[int, int]:
        return self.r1 - self.r0, self.c1 - self.c0

    @property
    def area(self) -> int:
        h, w = self.shape
        return h * w

    def is_empty(self) -> bool:
        return self.r0 == self.r1 or self.c0 == self.c1

    def intersect(self, other: "Extent") -> "Extent":
        r0 = max(self.r0, other.r0)
        r1 = min(self.r1, other.r1)
        c0 = max(self.c0, other.c0)
        c1 = min(self.c1, other.c1)
        if r1 <= r0 or c1 <= c0:
            return Extent(r0, r0, c0, c0)
        return Extent(r0, r1, c0, c1)

    def union(self, other: "Extent") -> "Extent":
        return Extent(
            min(self.r0, other.r0),
            max(self.r1, other.r1),
            min(self.c0, other.c0),
            max(self.c1, other.c1),
        )

    def contains(self, other: "Extent") -> bool:
        return (
            self.r0 <= other.r0
            and other.r1 <= self.r1
            and self.c0 <= other.c0
            and other.c1 <= self.c1
        )

    def contains_cell(self, r: int, c: int) -> bool:
        return self.r0 <= r < self.r1 and self.c0 <= c < self.c1

    def shifted(self, dr: int, dc: int) -> "Extent":
        return Extent(self.r0 + dr, self.r1 + dr, self.c0 + dc, self.c1 + dc)

    def split_longest(self) -> tuple["Extent", "Extent"]:
        """沿较长轴对半切开，供分块规划器递归使用。"""
        h, w = self.shape
        if h >= w:
            mid = self.r0 + h // 2
            if mid == self.r0 or mid == self.r1:
                raise ValueError("extent 已无法继续切分")
            return (
                Extent(self.r0, mid, self.c0, self.c1),
                Extent(mid, self.r1, self.c0, self.c1),
            )
        mid = self.c0 + w // 2
        if mid == self.c0 or mid == self.c1:
            raise ValueError("extent 已无法继续切分")
        return (
            Extent(self.r0, self.r1, self.c0, mid),
            Extent(self.r0, self.r1, mid, self.c1),
        )


@dataclass(frozen=True)
class Grid:
    """一张全图规则网格：形状、原点、像素间距（行、列方向）。"""

    shape: tuple[int, int]
    channels: int
    origin: tuple[float, float]
    resolution: tuple[float, float]

    @property
    def extent(self) -> Extent:
        return Extent(0, self.shape[0], 0, self.shape[1])

    def world_center(self, r: int, c: int) -> tuple[float, float]:
        return (
            self.origin[0] + r * self.resolution[0],
            self.origin[1] + c * self.resolution[1],
        )


def effective_width(kernel: int, dilation: int) -> int:
    """对单轴长度 L，核的有效宽度为 (kernel-1)*dilation+1。"""
    return (kernel - 1) * dilation + 1


def output_length(length: int, kernel: int, dilation: int,
                  pad_before: int, pad_after: int, stride: int,
                  phase: int = 0) -> int:
    """出轴长度：max(0, 1+floor((L+pad-前+pad-后-phase-有效宽度)/stride))。"""
    width = effective_width(kernel, dilation)
    numerator = length + pad_before + pad_after - phase - width
    return max(0, 1 + numerator // stride)


def first_tap(output_index: int, stride: int, pad_before: int,
              phase: int = 0) -> int:
    """第 t 个输出的首个抽头输入下标：t*stride - pad_before + phase。"""
    return output_index * stride - pad_before + phase


def tap_centers(output_index: int, kernel: int, dilation: int,
                stride: int, pad_before: int, phase: int = 0) -> tuple[float, float]:
    """返回该输出在输入轴上的 (首个抽头, 中心)。

    中心 = 首个抽头 + (有效宽度-1)/2，偶数核时中心是半整数。
    """
    start = first_tap(output_index, stride, pad_before, phase)
    center = start + (effective_width(kernel, dilation) - 1) / 2.0
    return start, center


def conv_output_grid(node, in_grid: Grid) -> Grid:
    """由 conv2d / avg_pool 节点推导输出网格。

    输出原点沿用输入原点：输出 t 的中心 = origin + t*stride*resolution
    + (phase - pad_before + (有效宽度-1)/2) * resolution。
    入参可以是网络资料中的 dict，也可以是 network.Node。
    """
    node = _as_dict(node)
    kh, kw = _kernel_hw(node)
    dh, dw = _pair(node.get("dilation", [1, 1]))
    sh, sw = _pair(node.get("stride", [1, 1]))
    pt, pb, pl, pr = _quad(node.get("padding", [0, 0, 0, 0]))
    ph, pw = _pair(node.get("phase", [0, 0]))
    h, w = in_grid.shape
    out_h = output_length(h, kh, dh, pt, pb, sh, ph)
    out_w = output_length(w, kw, dw, pl, pr, sw, pw)
    channels = _out_channels(node, in_grid.channels)
    origin_r = (
        in_grid.origin[0]
        + (ph - pt + (effective_width(kh, dh) - 1) / 2.0) * in_grid.resolution[0]
    )
    origin_c = (
        in_grid.origin[1]
        + (pw - pl + (effective_width(kw, dw) - 1) / 2.0) * in_grid.resolution[1]
    )
    return Grid(
        shape=(out_h, out_w),
        channels=channels,
        origin=(origin_r, origin_c),
        resolution=(
            in_grid.resolution[0] * sh,
            in_grid.resolution[1] * sw,
        ),
    )


def conv_parent_extent(node, out_extent: Extent) -> Extent:
    """输出窗口在父网格上需要覆盖的整数输入下标范围。

    由每个输出轴的首尾抽头推出；落在真实网格之外的抽头交给填充规则处理，
    这里只给出需要查看的下标跨度。
    """
    node = _as_dict(node)
    kh, kw = _kernel_hw(node)
    dh, dw = _pair(node.get("dilation", [1, 1]))
    sh, sw = _pair(node.get("stride", [1, 1]))
    pt, pb, pl, pr = _quad(node.get("padding", [0, 0, 0, 0]))
    ph, pw = _pair(node.get("phase", [0, 0]))
    if out_extent.is_empty():
        return out_extent
    r_lo = first_tap(out_extent.r0, sh, pt, ph)
    r_hi_t = first_tap(out_extent.r1 - 1, sh, pt, ph) + (kh - 1) * dh
    c_lo = first_tap(out_extent.c0, sw, pl, pw)
    c_hi_t = first_tap(out_extent.c1 - 1, sw, pl, pw) + (kw - 1) * dw
    return Extent(
        int(_floor_int(r_lo)),
        int(_ceil_int(r_hi_t)) + 1,
        int(_floor_int(c_lo)),
        int(_ceil_int(c_hi_t)) + 1,
    )


def resample_parent_extent(src_grid: Grid, dst_grid: Grid,
                           dst_extent: Extent) -> Extent:
    """resample 目标窗口在来源网格上需要的邻格跨度。

    按下游格心对应到来源全图位置，再取贡献权重非零的邻格（双线性为左右/上下各一）。
    来源网格的真实边界由调用方裁剪，边缘延展在执行器里做。
    """
    if dst_extent.is_empty():
        return dst_extent
    r_positions = [
        (dst_grid.world_center(r, c)[0] - src_grid.origin[0])
        / src_grid.resolution[0]
        for r in (dst_extent.r0, dst_extent.r1 - 1)
        for c in (dst_extent.c0,)
    ]
    c_positions = [
        (dst_grid.world_center(r, c)[1] - src_grid.origin[1])
        / src_grid.resolution[1]
        for r in (dst_extent.r0,)
        for c in (dst_extent.c0, dst_extent.c1 - 1)
    ]
    r0 = int(_floor_int(min(r_positions)))
    r1 = int(_ceil_int(max(r_positions))) + 1
    c0 = int(_floor_int(min(c_positions)))
    c1 = int(_ceil_int(max(c_positions))) + 1
    return Extent(r0, r1, c0, c1)


def same_ground_alignment(grid_a: Grid, grid_b: Grid) -> bool:
    """add 两支是否代表同一地面坐标：原点、间距、形状必须一致。"""
    return (
        grid_a.shape == grid_b.shape
        and grid_a.resolution == grid_b.resolution
        and grid_a.origin == grid_b.origin
    )


def _floor_int(x: float) -> int:
    # 抽头位置本身是整数表达式，浮点只用于 resample 的世界坐标反算。
    import math

    return math.floor(x)


def _ceil_int(x: float) -> int:
    import math

    return math.ceil(x)


def _kernel_hw(node) -> tuple[int, int]:
    node = _as_dict(node)
    if node["op"] == "avg_pool":
        return _pair(node["size"])
    kernel = node["kernel"]
    if isinstance(kernel[0], (list, tuple)) and not isinstance(
            kernel[0][0], (list, tuple)):
        # 二维单通道简写。
        return len(kernel), len(kernel[0])
    # 规范化 4D 核 [Oc, Kh, Kw, Ic]。
    return kernel.shape[1], kernel.shape[2]


def _out_channels(node, in_channels: int) -> int:
    node = _as_dict(node)
    if node["op"] == "avg_pool":
        return in_channels
    kernel = node["kernel"]
    # 规范化后始终是 [Oc, Kh, Kw, Ic]，简写核的 Oc 为 1。
    return len(kernel)


def _as_dict(node) -> dict:
    if hasattr(node, "params"):
        return {"op": node.op, **node.params}
    return node


def _pair(value: Sequence[int]) -> tuple[int, int]:
    return int(value[0]), int(value[1])


def _quad(value: Sequence[int]) -> tuple[int, int, int, int]:
    return int(value[0]), int(value[1]), int(value[2]), int(value[3])
