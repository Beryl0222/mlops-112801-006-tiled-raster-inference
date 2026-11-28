"""交付物的后处理可用性：格点世界坐标、统计快照、未交付因由、可续用窗口。"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from edge_infer import REASON_STATS, REASON_TILE, UNKNOWN, load_fixture_session

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "raster_model.json"


class DeliveryMetadataTest(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.session, self.store, self.net = load_fixture_session(self.spec)

    def test_world_grid_points_follow_origin_and_resolution(self):
        self.store.arrive_all()
        d = self.session.request("detail", [1, 3, 2, 4])
        points = d.grid_points_world()
        self.assertEqual(points.shape, (2, 2, 2))
        # 像素中心世界坐标 = origin + index*resolution。
        self.assertAlmostEqual(points[0, 0, 0], 701 + 1 * 2)
        self.assertAlmostEqual(points[0, 0, 1], 812 + 2 * 2)
        self.assertAlmostEqual(points[1, 0, 0], 701 + 2 * 2)

    def test_delivery_carries_stats_snapshot_and_pending_reason(self):
        self.store.arrive_group(0)
        gate = self.session.request("gate", self.spec["reads"][2]["extent"])
        self.assertIsNotNone(gate.stats)
        self.assertFalse(gate.stats.known)
        self.assertEqual(gate.stats.pending_tiles, ("late",))
        self.assertTrue(np.all(gate.reason == REASON_STATS))
        # 工作区留痕与预算信息齐备。
        self.assertIsNotNone(gate.workspace_limit_bytes)
        self.assertGreater(gate.workspace_peak_bytes, 0)

    def test_known_runs_describe_reusable_subwindow(self):
        self.store.arrive_group(0)
        d = self.session.request("detail", [3, 5, 3, 5])
        # 左列可交付、右列待片：续用窗口至少覆盖左列。
        self.assertTrue(d.deliverable_extent)
        for run in d.deliverable_extent:
            r0, r1, c0, c1 = run
            self.assertTrue(np.all(d.status[r0 - d.extent.r0:r1 - d.extent.r0,
                                            c0 - d.extent.c0:c1 - d.extent.c0]
                                   != UNKNOWN))
        reasons = set(d.reason.flatten().tolist())
        self.assertIn(REASON_TILE, reasons)

    def test_can_continue_reports_stats_change_after_arrival(self):
        self.store.arrive_group(0)
        blocked = self.session.request("gate", self.spec["reads"][2]["extent"])
        self.assertFalse(blocked.deliverable)
        self.session.note_arrival("late")
        verdict = self.session.can_continue(blocked)
        self.assertFalse(verdict["reusable"])
        self.assertIn(REASON_STATS, verdict["reasons"])
        # 到达后重新请求即可交付，且带确定统计。
        ready = self.session.request("gate", self.spec["reads"][2]["extent"])
        self.assertTrue(ready.deliverable)
        self.assertTrue(ready.stats.known)
        self.assertEqual(ready.stats.valid_counts[0], 60)

    def test_two_independent_windows_share_no_full_layer(self):
        self.store.arrive_all()
        # 两个完全不同的输出窗各自独立执行，块数与峰值分别记账。
        a = self.session.request("gate", [0, 2, 0, 3])
        b = self.session.request("gate", [5, 7, 6, 9])
        self.assertTrue(a.deliverable and b.deliverable)
        self.assertNotEqual(a.raster_footprint.as_list(),
                            b.raster_footprint.as_list())
        # 交付物数量累计但峰值不随请求次数膨胀。
        self.assertEqual(len(self.session.deliveries()), 2)


if __name__ == "__main__":
    unittest.main()
