"""大幅规则片网（load 段）的工作区压力与分块流式测试。

整幅栅格远超 workspace_bytes，验证：
* 任何请求都不会物化整层（追踪 Ledger 峰值与大数组分配）；
* 分块流式结果与稠密参考在子窗口上一致；
* 全图统计在分块扫描下与一次性统计同口径；
* 缺片到达前后可交付性与门控失效行为正确。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from edge_infer import (
    DenseReference,
    REASON_STATS,
    UNKNOWN,
    VALID,
    WorkspaceExceeded,
    apply_edit,
    build_load_store,
    load_network,
)
from edge_infer.engine import Session
from edge_infer.geometry import Extent
from edge_infer.field import Ledger


def pressure_network(channels: int) -> dict:
    """一份与 load.channels 兼容的合法多支路网络（含跨分辨率与门控）。"""
    return {
        "nodes": [
            {
                "name": "detail",
                "op": "conv2d",
                "from": ["raster"],
                "kernel": _kernel(channels, channels),
                "padding": [1, 1, 1, 1],
                "stride": [1, 1],
                "dilation": [1, 1],
                "void_fill": 0.0,
            },
            {
                "name": "coarse",
                "op": "avg_pool",
                "from": ["raster"],
                "size": [3, 3],
                "padding": [1, 1, 1, 1],
                "stride": [2, 2],
                "phase": [0, 0],
            },
            {
                "name": "up",
                "op": "resample",
                "from": ["coarse"],
                "grid_like": "detail",
                "mode": "bilinear",
            },
            {
                "name": "join",
                "op": "add",
                "from": ["detail", "up"],
            },
            {"name": "mean", "op": "global_mean", "from": ["raster"]},
            {"name": "gate", "op": "gate", "from": ["join", "mean"],
             "scale": 0.25},
        ]
    }


def _kernel(in_ch: int, out_ch: int) -> list:
    rng = np.random.default_rng(np.random.SeedSequence([7, in_ch]))
    k = rng.normal(size=(out_ch, 3, 3, in_ch)).astype(np.float32)
    return k.tolist()


class PressureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 取一个比资料 load 段小得多、但整层仍超预算的尺寸，保持测试轻量。
        cls.shape = (129, 193)
        cls.tile = (64, 64)
        cls.channels = 4
        cls.budget = 200_000
        cls.store, cls.load_spec = build_load_store(
            cls.shape, cls.tile, cls.channels, seed=545,
            origin=(701.0, 812.0), resolution=(2.0, 2.0),
        )
        cls.net = load_network(pressure_network(cls.channels), cls.store.grid)
        cls.session = Session(cls.net, cls.store, cls.budget)

    def test_full_layer_does_not_fit_budget(self):
        full = (self.shape[0] * self.shape[1] * self.channels * 4
                + self.shape[0] * self.shape[1])
        self.assertGreater(full, self.budget)

    def test_requests_never_materialize_full_layer(self):
        self.store.arrive_all()
        # 拦截超大分配：任何单个缓冲都不得接近整层规模。
        alloc_sizes: list[int] = []
        orig = Ledger.alloc_raw

        def spy(self_, shape, dtype=np.float32):
            arr = orig(self_, shape, dtype)
            alloc_sizes.append(arr.nbytes)
            return arr

        Ledger.alloc_raw = spy
        try:
            d = self.session.request("join", [10, 40, 20, 70])
        finally:
            Ledger.alloc_raw = orig
        self.assertTrue(d.deliverable)
        full_bytes = self.shape[0] * self.shape[1] * self.channels * 4
        self.assertLess(max(alloc_sizes), full_bytes // 4)
        self.assertLessEqual(d.workspace_peak_bytes, self.budget)

    def test_streaming_matches_dense_reference_on_subwindows(self):
        self.store.arrive_all()
        reference = DenseReference(self.net, self.store)
        for extent in ([0, 30, 0, 40], [100, 129, 160, 193],
                       [60, 80, 60, 120]):
            for output in ("detail", "coarse", "up", "join", "gate"):
                node = self.net.node(output)
                clipped = node.grid.extent.intersect(Extent.of(extent))
                if clipped.is_empty():
                    continue
                delivery = self.session.request(output, clipped.as_list())
                reference.assert_matches(delivery)

    def test_partial_arrival_blocks_gate_but_not_local_detail(self):
        self.store.reset_arrivals()
        # 只到第一行片组。
        self.store.arrive_group(0)
        local = self.session.request("detail", [2, 10, 2, 10])
        self.assertTrue(local.deliverable)
        gate = self.session.request("gate", [2, 10, 2, 10])
        self.assertFalse(gate.deliverable)
        self.assertTrue(np.all(gate.reason == REASON_STATS))

    def test_stats_streaming_equivalent_to_single_pass(self):
        self.store.arrive_all()
        from edge_infer.stats import prepare_global_mean
        from edge_infer.planner import plan_stats_blocks

        ledger = Ledger(self.budget)
        blocks = plan_stats_blocks(self.store.grid, self.budget,
                                   self.channels)
        self.assertGreater(len(blocks), 1)
        snap = prepare_global_mean(self.store, blocks, ledger)
        self.assertTrue(snap.known)
        # 一次性参考统计。
        full = self.store.read_block(self.store.grid.extent, Ledger(None))
        valid = full.valid_mask()
        expect = full.data[valid, :].mean(axis=0)
        np.testing.assert_allclose(snap.means, expect, atol=1e-6, rtol=1e-6)
        self.assertEqual(int(snap.valid_counts.sum()),
                         int(np.count_nonzero(valid)) * self.channels)

    def test_budget_hard_limit_enforced(self):
        self.store.arrive_all()
        tight = Session(self.net, self.store, 256)
        with self.assertRaises(WorkspaceExceeded):
            tight.request("detail", [0, 5, 0, 5])


class RetilingTest(unittest.TestCase):
    """同一合成规则换成新的分块方式，结果与交付语义保持一致。"""

    def test_fixture_network_runs_on_retiled_regular_grid(self):
        import json

        root = Path(__file__).resolve().parents[1]
        spec = json.loads((root / "fixtures" / "raster_model.json")
                          .read_text(encoding="utf-8"))
        net_spec = {"nodes": spec["nodes"]}
        store_a, _ = build_load_store((40, 55), (16, 16), 1, seed=545)
        store_b, _ = build_load_store((40, 55), (23, 13), 1, seed=545)
        na = load_network(net_spec, store_a.grid)
        nb = load_network(net_spec, store_b.grid)
        store_a.arrive_all()
        store_b.arrive_all()
        da = Session(na, store_a, None).request("join", [5, 25, 10, 40])
        db = Session(nb, store_b, None).request("join", [5, 25, 10, 40])
        np.testing.assert_allclose(da.data, db.data, atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(da.status, db.status)

    def test_edited_network_is_also_legal_and_matches_reference(self):
        import json

        root = Path(__file__).resolve().parents[1]
        spec = json.loads((root / "fixtures" / "raster_model.json")
                          .read_text(encoding="utf-8"))
        edited = apply_edit(spec, spec["alternate"]["edit"])
        from edge_infer import load_fixture_session

        sess, st, _ = load_fixture_session(spec)
        net = load_network(edited, st.grid)
        sess.network = net
        st.arrive_all()
        reference = DenseReference(net, st)
        for name in spec["alternate"]["reads"]:
            node = net.node(name)
            delivery = sess.request(name, node.grid.extent.as_list())
            reference.assert_matches(delivery)
    def test_different_tile_grids_agree(self):
        spec_net = pressure_network(2)
        store_a, _ = build_load_store((97, 131), (32, 32), 2, seed=11)
        store_b, _ = build_load_store((97, 131), (40, 27), 2, seed=11)
        net_a = load_network(spec_net, store_a.grid)
        net_b = load_network(spec_net, store_b.grid)
        store_a.arrive_all()
        store_b.arrive_all()
        sess_a = Session(net_a, store_a, None)
        sess_b = Session(net_b, store_b, None)
        window = [10, 50, 20, 90]
        da = sess_a.request("join", window)
        db = sess_b.request("join", window)
        np.testing.assert_allclose(da.data, db.data, atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(da.status, db.status)

    def test_retiled_pending_tile_blocks_same_cells(self):
        spec_net = pressure_network(1)
        store_a, _ = build_load_store((80, 80), (32, 32), 1, seed=5)
        store_b, _ = build_load_store((80, 80), (47, 47), 1, seed=5)
        # 各自扣留最后一张片。
        name_a = list(store_a._tiles)[-1]
        name_b = list(store_b._tiles)[-1]
        store_a.arrive(*[n for n in store_a._tiles if n != name_a])
        store_b.arrive(*[n for n in store_b._tiles if n != name_b])
        net_a = load_network(spec_net, store_a.grid)
        net_b = load_network(spec_net, store_b.grid)
        ma = Session(net_a, store_a, None).inspect("detail", [0, 80, 0, 80])
        mb = Session(net_b, store_b, None).inspect("detail", [0, 80, 0, 80])
        # 两种分块都把未覆盖格判成未知；已知区域的确定性结论一致。
        self.assertTrue(np.any(ma.status == UNKNOWN))
        self.assertTrue(np.any(mb.status == UNKNOWN))
        # 全图中心远离两种分块的末片，应当都已知。
        self.assertEqual(int(ma.status[40, 40]), VALID)
        self.assertEqual(int(mb.status[40, 40]), VALID)


if __name__ == "__main__":
    unittest.main()
