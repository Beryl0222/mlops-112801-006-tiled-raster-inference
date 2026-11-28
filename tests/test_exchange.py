import json
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


class ExchangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "fixtures" / "raster_model.json"
        cls.data = json.loads(source.read_text(encoding="utf-8"))

    def test_missing_tile_is_outside_first_local_window_but_in_the_gate(self):
        local = self.data["reads"][0]["extent"]
        late = self.data["tiles"]["late"]["extent"]
        self.assertLess(local[1], late[0])
        statistics = next(node for node in self.data["nodes"] if node["name"] == "mean")
        self.assertEqual(statistics["from"], ["raster"])
        self.assertIn("mean", next(node for node in self.data["nodes"] if node["name"] == "gate")["from"])

    def test_tile_intersection_and_void_use_one_global_identity(self):
        north = self.data["tiles"]["north"]
        east = self.data["tiles"]["east"]
        row, col = 2, 5
        for tile in (north, east):
            i0, i1, j0, j1 = tile["extent"]
            self.assertTrue(i0 <= row < i1 and j0 <= col < j1)
            self.assertIn([row, col], tile["void"])
        self.assertEqual(north["seed"], east["seed"])

    def test_pressure_does_not_fit_as_a_whole_layer(self):
        load = self.data["load"]
        h, w = load["shape"]
        self.assertGreater(h * w * load["channels"] * np.dtype("float32").itemsize, load["workspace_bytes"])
        self.assertNotEqual(w % load["tile"][1], 0)
