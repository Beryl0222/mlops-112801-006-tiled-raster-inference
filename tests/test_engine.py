"""分块引擎端到端：缺片、void、全图统计、门控、交付复用与稠密参考校验。"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from edge_infer import (
    DenseReference,
    REASON_STATS,
    REASON_TILE,
    UNKNOWN,
    VALID,
    VOID,
    apply_edit,
    load_fixture_session,
    load_network,
)
from edge_infer.geometry import Extent

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "raster_model.json"


def load():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


class PartialArrivalTest(unittest.TestCase):
    def setUp(self):
        self.spec = load()
        self.session, self.store, self.net = load_fixture_session(self.spec)
        self.store.arrive_group(0)  # north/east/south，late 未到

    def test_local_window_not_touching_late_is_delivered_without_padding_seam(self):
        read = self.spec["reads"][0]  # detail [0,3,3,7]
        delivery = self.session.request(read["output"], read["extent"])
        self.assertTrue(delivery.deliverable)
        # 接缝在列 5/6 之间：north 与 east 重叠列 5，不能出现 UNKNOWN 接缝。
        self.assertNotIn(UNKNOWN, set(np.unique(delivery.status).tolist()))
        # 该窗口的栅格足迹不触及 late。
        self.assertEqual(
            self.store.pending_tiles_touching(delivery.raster_footprint), []
        )

    def test_gate_window_is_blocked_by_missing_global_stats(self):
        read = self.spec["reads"][2]  # gate [0,3,3,7]
        delivery = self.session.request(read["output"], read["extent"])
        self.assertFalse(delivery.deliverable)
        self.assertTrue(np.all(delivery.status == UNKNOWN))
        self.assertTrue(np.all(delivery.reason == REASON_STATS))
        # 即使局部感受野够用，门控也必须等真正的统计值。
        self.assertIsNotNone(delivery.stats)
        self.assertFalse(delivery.stats.known)
        self.assertIn("waiting_tile", delivery.stats.reasons)

    def test_join_window_next_to_missing_tile_reports_tile_reason(self):
        # 该窗左列的感受野不触 late，右列触 late，呈混合状态。
        delivery = self.session.request("detail", [3, 5, 3, 5])
        self.assertFalse(delivery.deliverable)
        self.assertIn(REASON_TILE, set(delivery.reason.flatten().tolist()))
        # 不依赖 late 的格点仍可局部交付。
        self.assertTrue(np.any(delivery.status != UNKNOWN))
        self.assertTrue(np.any(delivery.status == UNKNOWN))
        # 同一窗口的轻量查询与实际数值求值结论一致。
        mask = self.session.inspect("detail", [3, 5, 3, 5])
        np.testing.assert_array_equal(mask.status, delivery.status)

    def test_independence_classification_across_multiple_windows(self):
        requests = [(r["output"], r["extent"]) for r in self.spec["reads"]]
        independent = self.session.outputs_independent_of("late", requests)
        # detail 窗与第一个 gate 窗（同 detail 足迹）不依赖 late；join 与
        # 右下角 gate 窗依赖。
        self.assertEqual(independent, [0, 2])

    def test_void_cells_are_known_and_global_mean_excludes_them(self):
        # (1,1) 是 north 的确定 void，detail 卷积把它当已知 void_fill=0。
        mask = self.session.inspect("detail", [0, 3, 0, 3])
        # 卷积中心格有其它真实抽头，因此输出有效而非未知，void 按 void_fill 参与。
        self.assertEqual(int(mask.status[1, 1]), VALID)
        self.assertNotIn(UNKNOWN, set(np.unique(mask.status).tolist()))


    def test_mask_and_numeric_paths_agree_under_every_arrival_prefix(self):
        spec = load()
        for prefix in range(1, len(spec["arrivals"]) + 1):
            session, store, net = load_fixture_session(spec)
            for g in range(prefix):
                store.arrive_group(g)
            for read in spec["reads"]:
                node = net.node(read["output"])
                extent = Extent.of(read["extent"])
                if not node.grid.extent.contains(extent):
                    continue
                delivery = session.request(read["output"], read["extent"])
                mask = session.inspect(read["output"], read["extent"])
                np.testing.assert_array_equal(mask.status, delivery.status)
                np.testing.assert_array_equal(mask.reason, delivery.reason)


class FullArrivalReferenceTest(unittest.TestCase):
    def setUp(self):
        self.spec = load()
        self.session, self.store, self.net = load_fixture_session(self.spec)
        self.store.arrive_all()

    def test_global_mean_uses_each_logical_cell_once(self):
        from edge_infer.field import Ledger

        stats = self.session._ensure_stats(Ledger(None), True)
        self.assertTrue(stats.known)
        # 全图 63 格，void 3 个（(1,1)、(2,5) 重叠只算一次、(5,6)）。
        self.assertEqual(int(stats.valid_counts[0]), 60)
        self.assertEqual(stats.void_count, 3)
        self.assertEqual(stats.unknown_count, 0)

    def test_stats_are_prepared_lazily_only_for_gated_outputs(self):
        # 仅请求不经过门控的 detail，不应触发全图统计扫描。
        self.assertIsNone(self.session.stats())
        self.session.request("detail", self.spec["reads"][0]["extent"])
        self.assertIsNone(self.session.stats())
        self.assertFalse(self.session._depends_on_stats("detail"))
        self.assertTrue(self.session._depends_on_stats("gate"))

    def test_all_read_windows_match_dense_reference(self):
        reference = DenseReference(self.net, self.store)
        for read in self.spec["reads"]:
            delivery = self.session.request(read["output"], read["extent"])
            self.assertTrue(delivery.deliverable, msg=str(read))
            reference.assert_matches(delivery)

    def test_full_grid_windows_at_every_node_match_reference(self):
        reference = DenseReference(self.net, self.store)
        for name, node in self.net.nodes.items():
            if node.op == "global_mean":
                continue
            delivery = self.session.request(name, node.grid.extent.as_list())
            reference.assert_matches(delivery)

    def test_window_crossing_tile_boundaries_and_image_edges(self):
        reference = DenseReference(self.net, self.store)
        # 跨 north/east 接缝、贴全图右边缘与下边缘的多个窗口。
        for extent in ([0, 7, 4, 9], [3, 7, 0, 9], [0, 2, 0, 9],
                       [5, 7, 6, 9]):
            for output in ("detail", "join", "gate"):
                node = self.net.node(output)
                clipped = node.grid.extent.intersect(Extent.of(extent))
                if clipped.is_empty():
                    continue
                delivery = self.session.request(output, clipped.as_list())
                reference.assert_matches(delivery)

    def test_blocking_does_not_change_results(self):
        reference = DenseReference(self.net, self.store)
        # 预算低于 join/gate 整窗估算、高于单格最深依赖的物理下限。
        budget = 700
        tiny = load_fixture_session(self.spec, workspace_bytes=budget)[0]
        tiny.store.arrive_all()
        split_seen = False
        for read in self.spec["reads"]:
            delivery = tiny.request(read["output"], read["extent"])
            split_seen = split_seen or delivery.block_count > 1
            reference.assert_matches(delivery)
            self.assertLessEqual(delivery.workspace_peak_bytes, budget)
        self.assertTrue(split_seen, "该预算下应至少有一个窗口被分块")

    def test_budget_below_physical_minimum_is_rejected(self):
        from edge_infer import WorkspaceExceeded

        impossible = load_fixture_session(self.spec, workspace_bytes=64)[0]
        impossible.store.arrive_all()
        with self.assertRaises(WorkspaceExceeded):
            impossible.request("detail", self.spec["reads"][0]["extent"])


class GateVersioningTest(unittest.TestCase):
    def test_new_tile_invalidates_gate_even_if_receptive_field_unaffected(self):
        spec = load()
        session, store, _ = load_fixture_session(spec)
        store.arrive_group(0)
        gate_window = spec["reads"][2]["extent"]
        first = session.request("gate", gate_window)
        self.assertFalse(first.deliverable)  # 统计未确定
        report = session.note_arrival("late")  # 内部完成到达登记
        self.assertEqual(report["stale_delivery_indices"], [0])
        second = session.request("gate", gate_window)
        self.assertTrue(second.deliverable)
        self.assertTrue(second.stats.known)
        # 旧交付明确不可继续使用，因由指向统计变化。
        verdict = session.can_continue(first)
        self.assertFalse(verdict["reusable"])

    def test_non_gated_delivery_survives_unrelated_late_tile(self):
        spec = load()
        session, store, _ = load_fixture_session(spec)
        store.arrive_group(0)
        detail = session.request("detail", spec["reads"][0]["extent"])
        self.assertTrue(detail.deliverable)
        session.note_arrival("late")
        verdict = session.can_continue(detail)
        self.assertTrue(verdict["reusable"], msg=str(verdict))

    def test_gate_delivery_reusable_when_stats_unchanged(self):
        spec = load()
        session, store, _ = load_fixture_session(spec)
        store.arrive_all()
        gate = session.request("gate", spec["reads"][3]["extent"])
        # 没有新瓦片、没有新统计：继续可用。
        self.assertTrue(session.can_continue(gate)["reusable"])


class AlternateNetworkTest(unittest.TestCase):
    def test_alternate_phase_network_matches_reference(self):
        spec = load()
        edited = apply_edit(spec, spec["alternate"]["edit"])
        session, store, _ = load_fixture_session(spec)
        network = load_network(edited, store.grid)
        session.network = network
        store.arrive_all()
        reference = DenseReference(network, store)
        for name in spec["alternate"]["reads"]:
            node = network.node(name)
            delivery = session.request(name, node.grid.extent.as_list())
            reference.assert_matches(delivery)


if __name__ == "__main__":
    unittest.main()
