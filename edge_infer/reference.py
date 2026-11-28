"""不切块的稠密参考实现。

全图数据齐备时，用与分块引擎相互独立的代码路径在整幅栅格上逐层求值，
供各请求窗口做数学校验（绝对 1e-6、相对 1e-6）。

参考实现不经过 Ledger，也不做分块，因此它同时验证了：
* 分块边界没有引入接缝效应；
* 跨分辨率支路的坐标换算与 add 对准；
* 门控统计口径与流式统计一致。
"""

from __future__ import annotations

import numpy as np

from .geometry import (
    UNKNOWN,
    VALID,
    VOID,
    Grid,
    first_tap,
)
from .network import Network
from .raster import RasterStore

_PAD = np.uint8(9)


class DenseReference:
    def __init__(self, network: Network, store: RasterStore):
        self.network = network
        self.store = store
        self.layers: dict[str, dict] = {}
        self.means: dict[str, np.ndarray | None] = {}
        self.mean_known: dict[str, bool] = {}
        self._run()

    def _raster_full(self) -> dict:
        grid = self.store.grid
        data = np.zeros(grid.shape + (grid.channels,), dtype=np.float32)
        status = np.empty(grid.shape, dtype=np.uint8)
        if self.store._vectorized:
            # 规则片网：直接向量化铺全图，再叠 void 与到达状态。
            from .raster import load_grid_values

            for name, tile in self.store._tiles.items():
                if name not in self.store.arrived_tiles():
                    continue
                values = (
                    tile.explicit
                    if tile.explicit is not None
                    else load_grid_values(tile.seed, tile.extent,
                                          grid.channels)
                )
                e = tile.extent
                data[e.r0:e.r1, e.c0:e.c1, :] = values
                for r, c in tile.voids:
                    status[r, c] = VOID
            for r in range(grid.shape[0]):
                for c in range(grid.shape[1]):
                    status[r, c] = self.store.cell_status(r, c)
            return {"data": data, "status": status, "grid": grid}
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                status[r, c] = self.store.cell_status(r, c)
                if status[r, c] != UNKNOWN:
                    tile = self.store._covering(r, c)[0]
                    if status[r, c] == VOID:
                        continue
                    for ch in range(grid.channels):
                        if tile.explicit is not None:
                            data[r, c, ch] = tile.explicit[
                                r - tile.extent.r0, c - tile.extent.c0, ch
                            ]
                        else:
                            from .raster import fixture_cell_value

                            data[r, c, ch] = fixture_cell_value(
                                tile.seed, r, c, ch
                            )
        return {"data": data, "status": status, "grid": grid}

    def _run(self) -> None:
        self.layers["raster"] = self._raster_full()
        for name in self.network.order:
            node = self.network.node(name)
            if node.op == "conv2d":
                self.layers[name] = self._conv(node)
            elif node.op == "avg_pool":
                self.layers[name] = self._pool(node)
            elif node.op == "resample":
                self.layers[name] = self._resample(node)
            elif node.op == "add":
                self.layers[name] = self._add(node)
            elif node.op == "global_mean":
                self._global_mean(node)
            elif node.op == "gate":
                self.layers[name] = self._gate(node)

    def _source(self, name: str) -> dict:
        return self.layers[name]

    def _padded(self, src: dict, node) -> tuple[np.ndarray, np.ndarray,
                                                 tuple[int, int]]:
        pt, pb, pl, pr = node.params["padding"]
        h, w = src["data"].shape[:2]
        values = np.zeros((h + pt + pb, w + pl + pr,
                           src["data"].shape[2]), dtype=np.float32)
        status = np.full((h + pt + pb, w + pl + pr), _PAD, dtype=np.uint8)
        # 缓冲内全局坐标 g 的本地下标为 g + (pad_before)。
        values[pt:pt + h, pl:pl + w, :] = src["data"]
        status[pt:pt + h, pl:pl + w] = src["status"]
        return values, status, (pt, pl)

    def _buf_index(self, global_index: int, pad_before: int) -> int:
        return global_index + pad_before

    def _conv(self, node) -> dict:
        src = self._source(node.sources[0])
        values, status, (pt, pl) = self._padded(src, node)
        kh, kw = node.kernel.shape[1:3]
        oc = node.kernel.shape[0]
        dh, dw = node.params["dilation"]
        sh, sw = node.params["stride"]
        ph, pw = node.params["phase"]
        out_h, out_w = node.grid.shape
        data = np.zeros((out_h, out_w, oc), dtype=np.float32)
        out_status = np.full((out_h, out_w), VALID, dtype=np.uint8)
        for r in range(out_h):
            r_start = first_tap(r, sh, pt, ph)
            for c in range(out_w):
                c_start = first_tap(c, sw, pl, pw)
                acc = np.zeros(oc, dtype=np.float64)
                saw_real = False
                unknown = False
                for ar in range(kh):
                    for ac in range(kw):
                        br = self._buf_index(r_start + ar * dh, pt)
                        bc = self._buf_index(c_start + ac * dw, pl)
                        tap = status[br, bc]
                        if tap == _PAD:
                            continue
                        saw_real = True
                        if tap == UNKNOWN:
                            unknown = True
                            continue
                        tap_v = (
                            np.full(src["data"].shape[2], node.void_fill,
                                    np.float32)
                            if tap == VOID else values[br, bc, :]
                        )
                        acc += node.kernel[:, ar, ac, :] @ tap_v
                if unknown:
                    out_status[r, c] = UNKNOWN
                elif not saw_real:
                    out_status[r, c] = VOID
                else:
                    data[r, c, :] = acc
        return {"data": data, "status": out_status, "grid": node.grid}

    def _pool(self, node) -> dict:
        src = self._source(node.sources[0])
        values, status, (pt, pl) = self._padded(src, node)
        kh, kw = node.params["size"]
        dh, dw = node.params["dilation"]
        sh, sw = node.params["stride"]
        ph, pw = node.params["phase"]
        ch = src["data"].shape[2]
        out_h, out_w = node.grid.shape
        data = np.zeros((out_h, out_w, ch), dtype=np.float32)
        out_status = np.full((out_h, out_w), VALID, dtype=np.uint8)
        for r in range(out_h):
            r_start = first_tap(r, sh, pt, ph)
            for c in range(out_w):
                c_start = first_tap(c, sw, pl, pw)
                total = np.zeros(ch, dtype=np.float64)
                count = 0
                unknown = False
                for ar in range(kh):
                    for ac in range(kw):
                        br = self._buf_index(r_start + ar * dh, pt)
                        bc = self._buf_index(c_start + ac * dw, pl)
                        tap = status[br, bc]
                        if tap == _PAD:
                            continue
                        if tap == UNKNOWN:
                            unknown = True
                        elif tap == VALID:
                            total += values[br, bc, :]
                            count += 1
                if unknown:
                    out_status[r, c] = UNKNOWN
                elif count == 0:
                    out_status[r, c] = VOID
                else:
                    data[r, c, :] = total / count
        return {"data": data, "status": out_status, "grid": node.grid}

    def _resample(self, node) -> dict:
        src = self._source(node.sources[0])
        src_grid: Grid = src["grid"]
        gh, gw = src_grid.shape
        out_h, out_w = node.grid.shape
        ch = src["data"].shape[2]
        data = np.zeros((out_h, out_w, ch), dtype=np.float32)
        out_status = np.full((out_h, out_w), VALID, dtype=np.uint8)
        for r in range(out_h):
            for c in range(out_w):
                wr = node.grid.origin[0] + r * node.grid.resolution[0]
                wc = node.grid.origin[1] + c * node.grid.resolution[1]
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
                acc = np.zeros(ch, dtype=np.float64)
                wsum = 0.0
                unknown = False
                saw = False
                for gr, gc, weight in corners:
                    if weight <= 0:
                        continue
                    cr = min(max(gr, 0), gh - 1)
                    cc = min(max(gc, 0), gw - 1)
                    tap = src["status"][cr, cc]
                    if tap == UNKNOWN:
                        unknown = True
                    elif tap == VALID:
                        acc += weight * src["data"][cr, cc, :]
                        wsum += weight
                        saw = True
                if unknown:
                    out_status[r, c] = UNKNOWN
                elif not saw:
                    out_status[r, c] = VOID
                else:
                    data[r, c, :] = acc / wsum
        return {"data": data, "status": out_status, "grid": node.grid}

    def _add(self, node) -> dict:
        a = self._source(node.sources[0])
        b = self._source(node.sources[1])
        va = a["data"]
        vb = b["data"]
        if va.shape[2] == 1 and node.grid.channels != 1:
            va = np.repeat(va, node.grid.channels, axis=2)
        if vb.shape[2] == 1 and node.grid.channels != 1:
            vb = np.repeat(vb, node.grid.channels, axis=2)
        status = np.where(
            (a["status"] == UNKNOWN) | (b["status"] == UNKNOWN),
            UNKNOWN,
            np.where((a["status"] == VOID) | (b["status"] == VOID),
                     VOID, VALID),
        ).astype(np.uint8)
        data = np.where(status[..., None] == VALID, va + vb, 0.0)
        return {"data": data.astype(np.float32), "status": status,
                "grid": node.grid}

    def _global_mean(self, node) -> None:
        src = self._source(node.sources[0])
        if np.any(src["status"] == UNKNOWN):
            self.mean_known[node.name] = False
            self.means[node.name] = None
            return
        valid = src["status"] == VALID
        if not np.any(valid):
            self.mean_known[node.name] = False
            self.means[node.name] = None
            return
        means = np.zeros(src["data"].shape[2], dtype=np.float64)
        for ch in range(src["data"].shape[2]):
            means[ch] = src["data"][valid, ch].mean()
        self.mean_known[node.name] = True
        self.means[node.name] = means

    def _gate(self, node) -> dict:
        feat = self._source(node.sources[0])
        known = self.mean_known.get(node.sources[1], False)
        data = np.zeros_like(feat["data"])
        if not known:
            status = np.full(feat["status"].shape, UNKNOWN, dtype=np.uint8)
        else:
            mean = self.means[node.sources[1]]
            if mean.shape[0] == 1 and feat["data"].shape[2] != 1:
                mean = np.repeat(mean, feat["data"].shape[2])
            factor = 1.0 + node.scale * mean
            status = feat["status"].copy()
            data = np.where(
                feat["status"][..., None] == VALID,
                feat["data"] * factor, 0.0
            ).astype(np.float32)
        return {"data": data, "status": status, "grid": node.grid}

    # ------------------------------------------------------------------
    def window(self, output: str, extent) -> dict:
        layer = self.layers[output]
        e = extent if hasattr(extent, "r0") else _extent(extent)
        return {
            "data": layer["data"][e.r0:e.r1, e.c0:e.c1, :].copy(),
            "status": layer["status"][e.r0:e.r1, e.c0:e.c1].copy(),
        }

    def assert_matches(self, delivery, atol: float = 1e-6,
                       rtol: float = 1e-6) -> None:
        """全图齐备时校验交付窗口与稠密参考逐格一致。"""
        ref = self.window(delivery.output, delivery.extent)
        if not np.array_equal(delivery.status, ref["status"]):
            raise AssertionError(
                f"{delivery.output} 状态不一致:\n"
                f"engine={delivery.status}\nreference={ref['status']}"
            )
        valid = delivery.status == VALID
        if np.any(valid):
            np.testing.assert_allclose(
                delivery.data[valid], ref["data"][valid],
                atol=atol, rtol=rtol,
                err_msg=f"{delivery.output} 数值与稠密参考不一致",
            )


def _extent(seq):
    from .geometry import Extent

    return Extent.of(seq)
