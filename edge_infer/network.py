"""导出网络描述的解析与校验。

网络是一张以 "raster" 为根的 DAG。每个节点携带 op、from、几何参数与权重。
本模块在装载时一次性完成：
* 核布局规范化（二维单通道简写 -> [Oc, Kh, Kw, Ic]）；
* 各节点输出 Grid 的全图推导（原点、步幅相位、有效域）；
* 跨分辨率支路在 add 处的同一地面坐标核对；
* 通道约定核对（add 广播、gate 广播、resample grid_like 等）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import (
    Grid,
    conv_output_grid,
    same_ground_alignment,
)

OPS = {"conv2d", "avg_pool", "resample", "add", "global_mean", "gate"}
RASTER = "raster"


@dataclass
class Node:
    name: str
    op: str
    sources: list[str]
    params: dict[str, Any]
    grid: Grid
    kernel: np.ndarray | None = None  # [Oc, Kh, Kw, Ic]
    scale: float | None = None
    void_fill: float = 0.0


@dataclass
class Network:
    nodes: dict[str, Node]
    order: list[str]
    raster_grid: Grid

    def node(self, name: str) -> Node:
        if name == RASTER:
            raise KeyError("raster 是输入根，不是计算节点")
        return self.nodes[name]

    def consumers(self, name: str) -> list[str]:
        return [n for n in self.order if name in self.nodes[n].sources]


def _normalize_kernel(raw: list) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 2:
        # 二维单通道简写：单输入/单输出通道。
        return arr[None, :, :, None]
    if arr.ndim != 4:
        raise ValueError(f"卷积核必须是 2D 简写或 4D [Oc,Kh,Kw,Ic]，实际 ndim={arr.ndim}")
    return arr


def _pair(values, name: str) -> tuple[int, int]:
    if len(values) != 2:
        raise ValueError(f"{name} 必须是长度 2 的行列对")
    return int(values[0]), int(values[1])


def _quad(values, name: str) -> tuple[int, int, int, int]:
    if len(values) != 4:
        raise ValueError(f"{name} 必须是 [上,下,左,右] 长度 4")
    return tuple(int(v) for v in values)  # type: ignore[return-value]


def load_network(spec: dict, raster_grid: Grid) -> Network:
    raw_nodes = spec["nodes"]
    names = [n["name"] for n in raw_nodes]
    if len(names) != len(set(names)):
        raise ValueError("网络节点名必须唯一")
    if RASTER in names:
        raise ValueError("raster 是保留的输入根名")

    nodes: dict[str, Node] = {}
    order: list[str] = []

    def resolve(node_spec: dict) -> Node:
        name = node_spec["name"]
        if name in nodes:
            return nodes[name]
        op = node_spec["op"]
        if op not in OPS:
            raise ValueError(f"节点 {name} 的未知算子 {op}")
        sources = list(node_spec.get("from", []))
        for src in sources:
            if src != RASTER and src not in names:
                raise ValueError(f"节点 {name} 引用了不存在的来源 {src}")
            if src != RASTER:
                resolve(next(n for n in raw_nodes if n["name"] == src))
        params = {k: v for k, v in node_spec.items()
                  if k not in ("name", "op", "from")}
        node = _build_node(name, op, sources, params, nodes, raster_grid)
        nodes[name] = node
        order.append(name)
        return node

    for node_spec in raw_nodes:
        resolve(node_spec)
    return Network(nodes=nodes, order=order, raster_grid=raster_grid)


def _grid_of(source: str, nodes: dict[str, Node], raster_grid: Grid) -> Grid:
    return raster_grid if source == RASTER else nodes[source].grid


def _build_node(name: str, op: str, sources: list[str], params: dict,
                nodes: dict[str, Node], raster_grid: Grid) -> Node:
    if op in ("conv2d", "avg_pool"):
        if len(sources) != 1:
            raise ValueError(f"节点 {name}：{op} 只接受单个来源")
        in_grid = _grid_of(sources[0], nodes, raster_grid)
        if op == "conv2d":
            kernel = _normalize_kernel(params["kernel"])
            if kernel.shape[3] != in_grid.channels:
                raise ValueError(
                    f"节点 {name}：核输入通道 {kernel.shape[3]} 与来源通道 "
                    f"{in_grid.channels} 不一致"
                )
            params["padding"] = _quad(params.get("padding", [0, 0, 0, 0]), "padding")
            params["stride"] = _pair(params.get("stride", [1, 1]), "stride")
            params["dilation"] = _pair(params.get("dilation", [1, 1]), "dilation")
            params.setdefault("phase", [0, 0])
            params["phase"] = _pair(params["phase"], "phase")
            params["kernel"] = kernel
            geom = {"op": "conv2d", **params}
            grid = conv_output_grid(geom, in_grid)
            if grid.channels != kernel.shape[0]:
                raise ValueError(f"节点 {name}：输出通道推导不一致")
            return Node(name, op, sources, params, grid,
                        kernel=kernel, void_fill=float(params.get("void_fill", 0.0)))
        # avg_pool
        params["size"] = _pair(params["size"], "size")
        params["padding"] = _quad(params.get("padding", [0, 0, 0, 0]), "padding")
        params["stride"] = _pair(params.get("stride", [1, 1]), "stride")
        params["dilation"] = _pair(params.get("dilation", [1, 1]), "dilation")
        params.setdefault("phase", [0, 0])
        params["phase"] = _pair(params["phase"], "phase")
        geom = {"op": "avg_pool", **params}
        grid = conv_output_grid(geom, in_grid)
        return Node(name, op, sources, params, grid)

    if op == "resample":
        if len(sources) != 1:
            raise ValueError(f"节点 {name}：resample 只接受单个来源")
        src_grid = _grid_of(sources[0], nodes, raster_grid)
        target_name = params.get("grid_like")
        if target_name is None:
            raise ValueError(f"节点 {name}：resample 需要 grid_like 指定目标格网")
        target_grid = _grid_of(target_name, nodes, raster_grid)
        mode = params.get("mode", "bilinear")
        if mode != "bilinear":
            raise ValueError(f"节点 {name}：仅支持 bilinear，得到 {mode}")
        return Node(name, op, sources, params, target_grid)

    if op == "add":
        if len(sources) != 2:
            raise ValueError(f"节点 {name}：add 必须有两个来源")
        ga = _grid_of(sources[0], nodes, raster_grid)
        gb = _grid_of(sources[1], nodes, raster_grid)
        # 两支有同一个输出索引时，还须核对它们代表同一地面坐标。
        if not same_ground_alignment(ga, gb):
            raise ValueError(
                f"节点 {name}：add 两支格网未对准同一地面坐标 "
                f"(origin {ga.origin} vs {gb.origin}, resolution "
                f"{ga.resolution} vs {gb.resolution})"
            )
        ca, cb = ga.channels, gb.channels
        if ca != cb and ca != 1 and cb != 1:
            raise ValueError(
                f"节点 {name}：add 通道 {ca}/{cb} 既不相等也无法单通道广播"
            )
        out_ch = max(ca, cb)
        grid = Grid(ga.shape, out_ch, ga.origin, ga.resolution)
        return Node(name, op, sources, params, grid)

    if op == "global_mean":
        if len(sources) != 1:
            raise ValueError(f"节点 {name}：global_mean 只接受单个来源")
        src_grid = _grid_of(sources[0], nodes, raster_grid)
        # 统计量按通道持有，几何上退化为单点。
        grid = Grid((1, 1), src_grid.channels, src_grid.origin,
                    src_grid.resolution)
        return Node(name, op, sources, params, grid)

    if op == "gate":
        if len(sources) != 2:
            raise ValueError(f"节点 {name}：gate 必须有 [特征, 全图均值] 两个来源")
        feat_grid = _grid_of(sources[0], nodes, raster_grid)
        mean_grid = _grid_of(sources[1], nodes, raster_grid)
        if mean_grid.channels != feat_grid.channels and mean_grid.channels != 1:
            raise ValueError(
                f"节点 {name}：门控均值通道 {mean_grid.channels} 与特征 "
                f"{feat_grid.channels} 不兼容"
            )
        return Node(
            name, op, sources, params,
            Grid(feat_grid.shape, feat_grid.channels,
                 feat_grid.origin, feat_grid.resolution),
            scale=float(params["scale"]),
        )

    raise ValueError(f"未实现的算子 {op}")


def apply_edit(spec: dict, edit: dict) -> dict:
    """返回把指定节点参数替换后的网络资料副本（供 alternate 网络使用）。"""
    import copy

    edited = copy.deepcopy(spec)
    target = edit["name"]
    for node in edited["nodes"]:
        if node["name"] == target:
            for key, value in edit.items():
                if key != "name":
                    node[key] = value
            break
    else:
        raise KeyError(f"alternate.edit 找不到节点 {target}")
    return edited
