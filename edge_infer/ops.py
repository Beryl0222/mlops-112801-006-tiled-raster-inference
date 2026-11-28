"""分块窗口上的算子执行器。

每个执行器只处理一个输出窗口，父字段由调度器按依赖窗口备好，所有临时量
经 Ledger 分配。坐标与通道约定全部来自 geometry/network 中的全图推导，
本文件只负责数值与状态传播。

状态传播总则（交换约定）：
* 只有图像真实边缘可以按网络指定的填充取值，缺片绝不冒充填充；
* 输入 void 按各算子的 void 规则作为已知参与；
* 任何决定统计口径的输入未知 -> 结果未知。
"""

from __future__ import annotations

import numpy as np

from .field import Field, Ledger, merge_status
from .geometry import (
    Extent,
    UNKNOWN,
    VALID,
    VOID,
    first_tap,
)
from .network import Node


def _padded_input(src: Field, node: Node, out_extent: Extent,
                  ledger: Ledger) -> tuple[np.ndarray, np.ndarray, Extent]:
    """把源字段连同网络填充放进一个带边框的缓冲。

    填充只能落在真实网格之外；缺片格保持 UNKNOWN，不会被零填充覆盖。
    返回 (带填充值缓冲, 带填充状态缓冲, 缓冲对应的全局 extent)。
    """
    pt, pb, pl, pr = node.params["padding"]
    grid_h, grid_w = src.extent.shape  # src 已被裁到全图有效域内
    buf_extent = Extent(
        src.extent.r0 - pt,
        src.extent.r1 + pb,
        src.extent.c0 - pl,
        src.extent.c1 + pr,
    )
    values = ledger.alloc_raw(
        (buf_extent.shape[0], buf_extent.shape[1], src.channels),
        dtype=np.float32,
    )
    status = ledger.alloc_raw(buf_extent.shape, dtype=np.uint8)
    values.fill(0.0)
    # 边框默认视为"真实网格外的填充抽头"，用单独的标记值，避免与 UNKNOWN 混淆。
    PAD = np.uint8(9)
    status.fill(PAD)
    rs = slice(src.extent.r0 - buf_extent.r0, src.extent.r1 - buf_extent.r0)
    cs = slice(src.extent.c0 - buf_extent.c0, src.extent.c1 - buf_extent.c0)
    values[rs, cs, :] = src.data
    status[rs, cs] = src.status
    return values, status, buf_extent


def run_conv(node: Node, src: Field, out_extent: Extent,
             ledger: Ledger) -> Field:
    kh, kw = node.kernel.shape[1:3]
    oc = node.kernel.shape[0]
    dh, dw = node.params["dilation"]
    sh, sw = node.params["stride"]
    ph, pw = node.params["phase"]
    pt, _, pl, _ = node.params["padding"]
    values, status, buf_extent = _padded_input(src, node, out_extent, ledger)
    PAD = np.uint8(9)
    out = ledger.alloc_field(out_extent, oc, node.grid.origin,
                             node.grid.resolution, node.grid.shape)
    h, w = out_extent.shape
    for i, r in enumerate(range(out_extent.r0, out_extent.r1)):
        r_start = first_tap(r, sh, pt, ph)
        for j, c in enumerate(range(out_extent.c0, out_extent.c1)):
            c_start = first_tap(c, sw, pl, pw)
            acc = np.zeros(oc, dtype=np.float64)
            saw_real = False
            unknown = False
            for ar in range(kh):
                gr = r_start + ar * dh
                br = gr - buf_extent.r0
                for ac in range(kw):
                    gc = c_start + ac * dw
                    bc = gc - buf_extent.c0
                    tap_status = status[br, bc]
                    if tap_status == PAD:
                        continue  # 固定零填充，抽头贡献为 0
                    saw_real = True
                    if tap_status == UNKNOWN:
                        unknown = True
                        continue
                    if tap_status == VOID:
                        # 输入 void 使用 void_fill 且作为已知。
                        tap_values = np.full(src.channels, node.void_fill,
                                             dtype=np.float32)
                    else:
                        tap_values = values[br, bc, :]
                    acc += node.kernel[:, ar, ac, :] @ tap_values
            if unknown:
                out.status[i, j] = UNKNOWN
            elif not saw_real:
                out.status[i, j] = VOID
            else:
                # 有至少一个实际非填充抽头即产出有效卷积值（void 抽头已按已知处理）。
                out.status[i, j] = VALID
                out.data[i, j, :] = acc.astype(np.float32)
    ledger.release_raw(values)
    ledger.release_raw(status)
    return out


def run_avg_pool(node: Node, src: Field, out_extent: Extent,
                 ledger: Ledger) -> Field:
    kh, kw = node.params["size"]
    dh, dw = node.params["dilation"]
    sh, sw = node.params["stride"]
    ph, pw = node.params["phase"]
    pt, _, pl, _ = node.params["padding"]
    values, status, buf_extent = _padded_input(src, node, out_extent, ledger)
    PAD = np.uint8(9)
    out = ledger.alloc_field(out_extent, src.channels, node.grid.origin,
                             node.grid.resolution, node.grid.shape)
    for i, r in enumerate(range(out_extent.r0, out_extent.r1)):
        r_start = first_tap(r, sh, pt, ph)
        for j, c in enumerate(range(out_extent.c0, out_extent.c1)):
            c_start = first_tap(c, sw, pl, pw)
            unknown = False
            valid_sum = np.zeros(src.channels, dtype=np.float64)
            valid_count = 0
            for ar in range(kh):
                gr = r_start + ar * dh
                br = gr - buf_extent.r0
                for ac in range(kw):
                    gc = c_start + ac * dw
                    bc = gc - buf_extent.c0
                    tap_status = status[br, bc]
                    if tap_status == PAD:
                        continue
                    if tap_status == UNKNOWN:
                        unknown = True
                    elif tap_status == VALID:
                        valid_sum += values[br, bc, :]
                        valid_count += 1
                    # VOID 抽头：已知但不计入有效平均。
            if unknown:
                out.status[i, j] = UNKNOWN
            elif valid_count == 0:
                out.status[i, j] = VOID  # 没有有效值时为 void
            else:
                out.status[i, j] = VALID
                out.data[i, j, :] = (valid_sum / valid_count).astype(np.float32)
    ledger.release_raw(values)
    ledger.release_raw(status)
    return out


def run_resample(node: Node, src: Field, out_extent: Extent,
                 ledger: Ledger) -> Field:
    """双线性重采样：下游格心 -> 来源全图位置，真实边界做边缘延展。"""
    out = ledger.alloc_field(out_extent, src.channels, node.grid.origin,
                             node.grid.resolution, node.grid.shape)
    gh, gw = src.full_shape
    src_origin = src.grid_origin
    src_res = src.resolution
    for i, r in enumerate(range(out_extent.r0, out_extent.r1)):
        for j, c in enumerate(range(out_extent.c0, out_extent.c1)):
            # 下游格心的世界坐标，再反算到来源全图位置。
            wr = (node.grid.origin[0]
                  + r * node.grid.resolution[0])
            wc = (node.grid.origin[1]
                  + c * node.grid.resolution[1])
            pr = (wr - src_origin[0]) / src_res[0]
            pc = (wc - src_origin[1]) / src_res[1]
            r0i = int(np.floor(pr))
            c0i = int(np.floor(pc))
            wr_frac = pr - r0i
            wc_frac = pc - c0i
            # (来源行, 来源列, 行权重*列权重)，真实边界在取数时边缘延展。
            corners = (
                (r0i,     c0i,     (1 - wr_frac) * (1 - wc_frac)),
                (r0i,     c0i + 1, (1 - wr_frac) * wc_frac),
                (r0i + 1, c0i,     wr_frac * (1 - wc_frac)),
                (r0i + 1, c0i + 1, wr_frac * wc_frac),
            )
            acc = np.zeros(src.channels, dtype=np.float64)
            wsum = 0.0
            unknown = False
            saw_valid = False
            for gr, gc, weight in corners:
                if weight <= 0.0:
                    continue
                cr = min(max(gr, 0), gh - 1)
                cc = min(max(gc, 0), gw - 1)
                if not src.extent.contains_cell(cr, cc):
                    unknown = True
                    continue
                # cr/cc 是来源全图下标，父字段起点可能不是 0。
                lr, lc = cr - src.extent.r0, cc - src.extent.c0
                tap_status = src.status[lr, lc]
                if tap_status == UNKNOWN:
                    unknown = True
                elif tap_status == VALID:
                    acc += weight * src.data[lr, lc, :]
                    wsum += weight
                    saw_valid = True
                # 已知 void：在剩余有效邻格上归一。
            if unknown:
                out.status[i, j] = UNKNOWN
            elif not saw_valid:
                out.status[i, j] = VOID
            else:
                out.status[i, j] = VALID
                out.data[i, j, :] = (acc / wsum).astype(np.float32)
    return out


def _source_full_shape(node: Node, src: Field) -> tuple[int, int]:
    return src.full_shape


def run_add(node: Node, a: Field, b: Field, out_extent: Extent,
            ledger: Ledger) -> Field:
    """残差合流：两支必须对准同一格心，可广播单通道，任一支 void 则 void。"""
    if a.extent != out_extent or b.extent != out_extent:
        raise ValueError("add 两支输入窗口必须与输出窗口同坐标")
    out = ledger.alloc_field(out_extent, node.grid.channels,
                             node.grid.origin, node.grid.resolution,
                             node.grid.shape)
    for i in range(out_extent.shape[0]):
        for j in range(out_extent.shape[1]):
            sa, sb = a.status[i, j], b.status[i, j]
            out.status[i, j] = merge_status(int(sa), int(sb))
            if out.status[i, j] == UNKNOWN:
                continue
            va = a.data[i, j, :]
            vb = b.data[i, j, :]
            if a.channels == 1 and out.channels != 1:
                va = np.repeat(va, out.channels)
            if b.channels == 1 and out.channels != 1:
                vb = np.repeat(vb, out.channels)
            if out.status[i, j] == VOID:
                continue
            out.data[i, j, :] = (va + vb).astype(np.float32)
    return out


def run_gate(node: Node, feat: Field, mean: np.ndarray,
             mean_known: bool, out_extent: Extent,
             ledger: Ledger) -> Field:
    """gate = input * (1 + scale * mean)；统计不可用时整窗不可交付。"""
    out = ledger.alloc_field(out_extent, feat.channels,
                             node.grid.origin, node.grid.resolution,
                             node.grid.shape)
    if not mean_known:
        out.status.fill(UNKNOWN)
        return out
    factor = 1.0 + node.scale * mean  # 形状 (C,) 或标量广播
    for i in range(out_extent.shape[0]):
        for j in range(out_extent.shape[1]):
            out.status[i, j] = feat.status[i, j]
            if feat.status[i, j] == VALID:
                out.data[i, j, :] = (feat.data[i, j, :] * factor).astype(np.float32)
    return out
