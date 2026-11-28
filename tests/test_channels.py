"""通道约定与扩展几何（4D 核、单通道广播、dilation、非单位 stride）测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from edge_infer import DenseReference
from edge_infer.engine import Session
from edge_infer.geometry import Grid, Extent
from edge_infer.network import load_network
from edge_infer.raster import RasterStore, TileSpec, load_grid_values


def _store(channels: int, size: int = 6, seed: int = 3):
    grid = Grid((size, size), channels, (10.0, 20.0), (2.0, 2.0))
    vals = load_grid_values(seed, Extent(0, size, 0, size), channels)
    tile = TileSpec("t", Extent(0, size, 0, size), seed, frozenset(), vals)
    store = RasterStore(grid, {"t": tile})
    store.arrive("t")
    return store


class ChannelAndGeometryTest(unittest.TestCase):
    def test_4d_kernel_broadcast_add_and_per_channel_gate(self):
        store = _store(3)
        rng = np.random.default_rng(1)
        kernel = rng.normal(size=(3, 3, 3, 3)).astype(np.float32)
        spec = {"nodes": [
            {"name": "c", "op": "conv2d", "from": ["raster"],
             "kernel": kernel.tolist(), "padding": [1, 1, 1, 1],
             "stride": [1, 1], "dilation": [1, 1], "void_fill": 0.0},
            {"name": "one", "op": "conv2d", "from": ["raster"],
             "kernel": np.ones((1, 1, 1, 3), np.float32).tolist(),
             "padding": [0, 0, 0, 0], "stride": [1, 1],
             "dilation": [1, 1]},
            {"name": "join", "op": "add", "from": ["c", "one"]},
            {"name": "mean", "op": "global_mean", "from": ["raster"]},
            {"name": "gate", "op": "gate", "from": ["join", "mean"],
             "scale": 0.1},
        ]}
        net = load_network(spec, store.grid)
        self.assertEqual(net.node("join").grid.channels, 3)
        session = Session(net, store, None)
        reference = DenseReference(net, store)
        for name in ("c", "one", "join", "gate"):
            node = net.node(name)
            delivery = session.request(name, node.grid.extent.as_list())
            reference.assert_matches(delivery)

    def test_dilation_and_strided_conv_geometry(self):
        store = _store(2, size=9)
        rng = np.random.default_rng(7)
        kernel = rng.normal(size=(2, 3, 3, 2)).astype(np.float32)
        spec = {"nodes": [
            {"name": "dc", "op": "conv2d", "from": ["raster"],
             "kernel": kernel.tolist(), "padding": [2, 2, 2, 2],
             "stride": [1, 1], "dilation": [2, 2], "void_fill": 0.0},
            {"name": "sc", "op": "conv2d", "from": ["raster"],
             "kernel": kernel.tolist(), "padding": [0, 0, 1, 1],
             "stride": [2, 3], "dilation": [1, 1], "void_fill": 0.0},
            {"name": "dp", "op": "avg_pool", "from": ["raster"],
             "size": [3, 3], "padding": [1, 1, 1, 1], "stride": [2, 2],
             "dilation": [2, 2], "phase": [0, 0]},
        ]}
        net = load_network(spec, store.grid)
        session = Session(net, store, None)
        reference = DenseReference(net, store)
        for name in ("dc", "sc", "dp"):
            node = net.node(name)
            delivery = session.request(name, node.grid.extent.as_list())
            reference.assert_matches(delivery)

    def test_incompatible_gate_channels_rejected(self):
        store = _store(3)
        spec = {"nodes": [
            {"name": "c2", "op": "conv2d", "from": ["raster"],
             "kernel": np.zeros((2, 1, 1, 3), np.float32).tolist(),
             "padding": [0, 0, 0, 0], "stride": [1, 1],
             "dilation": [1, 1]},
            {"name": "mean", "op": "global_mean", "from": ["raster"]},
            {"name": "gate", "op": "gate", "from": ["c2", "mean"],
             "scale": 0.1},
        ]}
        with self.assertRaises(ValueError):
            load_network(spec, store.grid)


if __name__ == "__main__":
    unittest.main()
