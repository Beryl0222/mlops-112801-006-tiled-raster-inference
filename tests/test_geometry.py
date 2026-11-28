"""几何坐标约定测试：步幅、相位、有效域、跨支路对准。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edge_infer.geometry import (
    Extent,
    effective_width,
    first_tap,
    output_length,
    tap_centers,
)
from edge_infer.network import load_network
from edge_infer.raster import build_fixture_store
import json


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "raster_model.json"


def load():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


class GeometryTest(unittest.TestCase):
    def test_output_length_formula(self):
        # L=9, kernel=3, dilation=1, pad 1+1, stride 2, phase 0：
        # 1 + floor((9+2-0-3)/2) = 1+4 = 5
        self.assertEqual(output_length(9, 3, 1, 1, 1, 2, 0), 5)
        # phase=1 整体平移：1 + floor((9+2-1-3)/2) = 1+3 = 4
        self.assertEqual(output_length(9, 3, 1, 1, 1, 2, 1), 4)
        self.assertEqual(effective_width(3, 2), 5)

    def test_first_tap_and_center_phase(self):
        self.assertEqual(first_tap(0, 2, 1, 0), -1)
        self.assertEqual(first_tap(0, 2, 1, 1), 0)
        start, center = tap_centers(0, 3, 1, 2, 1, 0)
        self.assertEqual(start, -1)
        self.assertEqual(center, 0.0)
        start, center = tap_centers(0, 3, 1, 2, 1, 1)
        self.assertEqual(start, 0)
        self.assertEqual(center, 1.0)

    def test_fixture_node_grids(self):
        spec = load()
        store = build_fixture_store(spec)
        net = load_network(spec, store.grid)
        detail = net.node("detail")
        self.assertEqual(detail.grid.shape, (7, 9))
        self.assertEqual(detail.grid.origin, store.grid.origin)
        coarse = net.node("coarse")
        # L=7,k=3,pad=2,stride=2,phase=0: 1+floor((7+2-3)/2)=4
        self.assertEqual(coarse.grid.shape, (4, 5))
        self.assertEqual(coarse.grid.resolution, (4.0, 4.0))
        up = net.node("up")
        # resample 对齐 detail 的全图格网。
        self.assertEqual(up.grid.shape, detail.grid.shape)
        self.assertEqual(up.grid.origin, detail.grid.origin)
        join = net.node("join")
        self.assertEqual(join.grid.origin, detail.grid.origin)

    def test_alternate_phase_shifts_coarse_grid_origin(self):
        from edge_infer.network import apply_edit

        spec = load()
        edited = apply_edit(spec, spec["alternate"]["edit"])
        store = build_fixture_store(spec)
        net = load_network(edited, store.grid)
        coarse = net.node("coarse")
        # phase 行方向 +1：首个抽头从 -1 变成 0，中心从 0 变成 1。
        self.assertAlmostEqual(coarse.grid.origin[0],
                               store.grid.origin[0] + store.grid.resolution[0])
        # L=7,phase=1: 1+floor((7+2-1-3)/2)=3
        self.assertEqual(coarse.grid.shape[0], 3)

    def test_extent_intersection_split(self):
        e = Extent(0, 4, 0, 6)
        a, b = e.split_longest()
        self.assertEqual(a.as_list(), [0, 4, 0, 3])
        self.assertEqual(b.as_list(), [0, 4, 3, 6])
        self.assertEqual(e.intersect(Extent(2, 9, 5, 9)).as_list(),
                         [2, 4, 5, 6])

    def test_add_misaligned_network_rejected(self):
        spec = load()
        bad = json.loads(json.dumps(spec))
        # 上采样支路改为与 coarse 同格网（间距 4），与 detail（间距 2）失配。
        for node in bad["nodes"]:
            if node["name"] == "up":
                node["grid_like"] = "coarse"
        store = build_fixture_store(spec)
        with self.assertRaises(ValueError):
            load_network(bad, store.grid)


if __name__ == "__main__":
    unittest.main()
