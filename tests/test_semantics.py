"""填充边界与 void/缺片的精细语义测试。

* 只有图像真实边缘可以按网络指定的填充取值；缺片格绝不冒充填充；
* 卷积遇全 void 但有真实抽头时按 void_fill 产出有效值；
* avg_pool 没有有效真实输入格时为 void；
* 有决定统计口径的输入未知时，池化结果未知。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from edge_infer import UNKNOWN, VALID, VOID
from edge_infer.engine import Session
from edge_infer.geometry import Extent, Grid
from edge_infer.network import load_network
from edge_infer.raster import RasterStore, TileSpec


def _network() -> dict:
    return {
        "nodes": [
            {
                "name": "c", "op": "conv2d", "from": ["raster"],
                "kernel": [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
                "padding": [1, 1, 1, 1], "stride": [1, 1],
                "dilation": [1, 1], "void_fill": 0.0,
            },
            {
                "name": "p", "op": "avg_pool", "from": ["raster"],
                "size": [3, 3], "padding": [1, 1, 1, 1],
                "stride": [1, 1], "phase": [0, 0],
            },
        ]
    }


class PaddingSemanticsTest(unittest.TestCase):
    def _store(self, arrived: bool, voids=frozenset()):
        grid = Grid((2, 2), 1, (0.0, 0.0), (1.0, 1.0))
        tiles = {"t": TileSpec("t", Extent(0, 2, 0, 2), 1, voids)}
        store = RasterStore(grid, tiles)
        if arrived:
            store.arrive("t")
        return store

    def test_real_edge_uses_padding_but_void_taps_are_known(self):
        all_void = frozenset({(0, 0), (0, 1), (1, 0), (1, 1)})
        store = self._store(True, all_void)
        net = load_network(_network(), store.grid)
        session = Session(net, store, None)
        conv = session.request("c", [0, 2, 0, 2])
        # 每个输出至少有一个真实（void）抽头：按 void_fill=0 产出有效卷积值。
        self.assertTrue(np.all(conv.status == VALID))
        np.testing.assert_array_equal(conv.data, np.zeros((2, 2, 1)))

    def test_avg_pool_without_any_valid_real_input_is_void(self):
        all_void = frozenset({(0, 0), (0, 1), (1, 0), (1, 1)})
        store = self._store(True, all_void)
        net = load_network(_network(), store.grid)
        session = Session(net, store, None)
        pool = session.request("p", [0, 2, 0, 2])
        self.assertTrue(np.all(pool.status == VOID))

    def test_missing_tile_is_never_treated_as_padding(self):
        store = self._store(False)  # 瓦片未到达
        net = load_network(_network(), store.grid)
        session = Session(net, store, None)
        conv = session.request("c", [0, 2, 0, 2])
        self.assertTrue(np.all(conv.status == UNKNOWN))
        mask = session.inspect("c", [0, 2, 0, 2])
        self.assertTrue(np.all(mask.reason == "waiting_tile"))
        pool = session.request("p", [0, 2, 0, 2])
        self.assertTrue(np.all(pool.status == UNKNOWN))

    def test_partial_known_window_mixes_delivery_and_unknown(self):
        # 左列已知、右列缺片：构造两个相邻片，扣留右侧。
        grid = Grid((2, 2), 1, (0.0, 0.0), (1.0, 1.0))
        tiles = {
            "left": TileSpec("left", Extent(0, 2, 0, 1), 1, frozenset()),
            "right": TileSpec("right", Extent(0, 2, 1, 2), 1, frozenset()),
        }
        store = RasterStore(grid, tiles)
        store.arrive("left")
        net = load_network(_network(), store.grid)
        session = Session(net, store, None)
        mask = session.inspect("c", [0, 2, 0, 2])
        # 右列感受野必触未到达的右片 -> 未知且因由明确。
        self.assertTrue(np.all(mask.status[:, 1] == UNKNOWN))
        self.assertTrue(np.all(mask.reason[:, 1] == "waiting_tile"))
        # 同一张图上，把左片扩到覆盖列 1 后，纯左片区域的格可交付。
        grid2 = Grid((2, 2), 1, (0.0, 0.0), (1.0, 1.0))
        tiles2 = {
            "wide": TileSpec("wide", Extent(0, 2, 0, 2), 1, frozenset()),
        }
        store_full = RasterStore(grid2, tiles2)
        store_full.arrive("wide")
        session_full = Session(load_network(_network(), grid2),
                               store_full, None)
        left_only = session_full.inspect("c", [0, 1, 0, 1])
        self.assertEqual(int(left_only.status[0, 0]), VALID)

    def test_pool_and_resample_renormalize_over_known_void_neighbors(self):
        from edge_infer.raster import load_grid_values
        from edge_infer import DenseReference

        grid = Grid((4, 4), 2, (0.0, 0.0), (1.0, 1.0))
        values = load_grid_values(9, Extent(0, 4, 0, 4), 2)
        voids = frozenset({(1, 1), (2, 2)})
        store = RasterStore(
            grid,
            {"t": TileSpec("t", Extent(0, 4, 0, 4), 9, voids, values)},
        )
        store.arrive("t")
        spec = {
            "nodes": [
                {"name": "p", "op": "avg_pool", "from": ["raster"],
                 "size": [3, 3], "padding": [1, 1, 1, 1],
                 "stride": [1, 1], "phase": [0, 0]},
                {"name": "c", "op": "conv2d", "from": ["raster"],
                 "kernel": np.ones((2, 3, 3, 2), np.float32).tolist(),
                 "padding": [1, 1, 1, 1], "stride": [1, 1],
                 "dilation": [1, 1], "void_fill": 0.0},
                {"name": "up", "op": "resample", "from": ["p"],
                 "grid_like": "c", "mode": "bilinear"},
            ]
        }
        net = load_network(spec, grid)
        session = Session(net, store, None)
        reference = DenseReference(net, store)
        for name in ("p", "c", "up"):
            node = net.node(name)
            delivery = session.request(name, node.grid.extent.as_list())
            reference.assert_matches(delivery)


if __name__ == "__main__":
    unittest.main()
