"""栅格存储语义：逻辑格唯一身份、重叠一致、冲突未知、void 与缺片区分。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np

from edge_infer import (
    REASON_CONFLICT,
    REASON_TILE,
    UNKNOWN,
    VALID,
    VOID,
)
from edge_infer.geometry import Extent, Grid
from edge_infer.raster import (
    RasterStore,
    TileSpec,
    build_fixture_store,
    fixture_cell_value,
    load_grid_values,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "raster_model.json"


class RasterSemanticsTest(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.store = build_fixture_store(self.spec)

    def test_overlapping_tiles_share_one_logical_identity(self):
        self.store.arrive("north", "east")
        # (2,5) 被两片同时覆盖且都是 void：消费一次，结论为确定 void。
        self.assertEqual(self.store.cell_status(2, 5), VOID)
        self.assertIsNone(self.store.cell_reason(2, 5))

    def test_pcg_values_match_between_overlapping_tiles(self):
        self.store.arrive("north", "east")
        # 同 seed 的重叠普通格在两片下取到同一个约定合成值。
        value = fixture_cell_value(545, 2, 6, 0)
        self.assertEqual(self.store.cell_status(2, 6), VALID)
        from edge_infer.field import Ledger

        field = self.store.read_block(Extent(2, 3, 6, 7), Ledger(None))
        self.assertAlmostEqual(float(field.data[0, 0, 0]), value, places=6)

    def test_missing_tile_is_unknown_not_void(self):
        self.store.arrive("north")
        # late 区域：缺片，不能当作真实无数据。
        self.assertEqual(self.store.cell_status(5, 7), UNKNOWN)
        self.assertEqual(self.store.cell_reason(5, 7), REASON_TILE)
        # north 内部的 void 是确定无效。
        self.assertEqual(self.store.cell_status(1, 1), VOID)

    def test_conflicting_overlap_makes_cell_unknown(self):
        grid = Grid((4, 4), 1, (0.0, 0.0), (1.0, 1.0))
        explicit_a = np.full((2, 2, 1), 1.0, dtype=np.float32)
        explicit_b = np.full((2, 2, 1), 2.0, dtype=np.float32)
        tiles = {
            "a": TileSpec("a", Extent(0, 2, 0, 2), 1, frozenset(), explicit_a),
            "b": TileSpec("b", Extent(1, 3, 1, 3), 1, frozenset(), explicit_b),
        }
        store = RasterStore(grid, tiles, [["a", "b"]])
        store.arrive("a", "b")
        # 重叠格 (1,1) 内容冲突 -> 未知，且因由是冲突而非缺片。
        self.assertEqual(store.cell_status(1, 1), UNKNOWN)
        self.assertEqual(store.cell_reason(1, 1), REASON_CONFLICT)
        # 非重叠格仍确定。
        self.assertEqual(store.cell_status(0, 0), VALID)
        self.assertEqual(store.cell_status(2, 2), VALID)

    def test_void_validity_conflict_is_unknown(self):
        grid = Grid((2, 2), 1, (0.0, 0.0), (1.0, 1.0))
        tiles = {
            "a": TileSpec("a", Extent(0, 2, 0, 2), 1, frozenset({(0, 0)})),
            "b": TileSpec("b", Extent(0, 2, 0, 2), 1, frozenset()),
        }
        store = RasterStore(grid, tiles)
        store.arrive("a", "b")
        self.assertEqual(store.cell_status(0, 0), UNKNOWN)
        self.assertEqual(store.cell_reason(0, 0), REASON_CONFLICT)

    def test_arrival_generation_and_pending_queries(self):
        self.assertEqual(self.store.pending_tiles(),
                         ["north", "east", "south", "late"])
        self.store.arrive_group(0)
        self.assertEqual(self.store.pending_tiles(), ["late"])
        gen = self.store.generation
        self.store.arrive("late")
        self.assertGreater(self.store.generation, gen)
        self.assertEqual(self.store.pending_tiles(), [])
        self.assertTrue(self.store.all_cells_known())

    def test_vectorized_loader_value_range_and_shape(self):
        values = load_grid_values(545, Extent(0, 64, 0, 64), 4)
        self.assertEqual(values.shape, (64, 64, 4))
        scaled = values * 32.0
        self.assertTrue(np.all(scaled >= -100.0 - 1e-6))
        self.assertTrue(np.all(scaled <= 100.0 + 1e-6))
        # 同一逻辑格确定性可复现。
        again = load_grid_values(545, Extent(0, 64, 0, 64), 4)
        np.testing.assert_array_equal(values, again)


if __name__ == "__main__":
    unittest.main()
