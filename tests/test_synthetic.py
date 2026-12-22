"""Tests on synthetic data only. Run from the repository folder: python -m unittest -v tests.test_synthetic"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd
import tifffile
import yaml
from openslide.deepzoom import DeepZoomGenerator
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
import FibrosisFigures
import FibrosisStatistics
import make_synthetic_data
from FibrosisReport import process_one_image
from Utils import figures
from Utils import statistics as st
from Utils.fibrosis_methods import red_minus_green, remove_small, stain_deconvolution
from Utils.geojson_mask import offset_inwards, rasterise

CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
CFG = CONFIG["image_analysis"]
EXPECTED = json.loads((ROOT / "tests" / "expected_synthetic.json").read_text())


def square(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.project = Path(cls.tmp.name) / "project"
        with contextlib.redirect_stdout(io.StringIO()):
            make_synthetic_data.main(cls.project)
        cls.out = Path(cls.tmp.name) / "out"
        cls.image = cls.project / "Images" / "synthetic_A.tiff"
        cls.row = process_one_image(cls.image, CFG, offset_px=5, report="full", output=cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def mask(self, *parts):
        return tifffile.imread(self.out.joinpath("Fibrosis Masks", *parts, "synthetic_A.tiff")) > 0

    def test_expected_pixel_counts(self):
        """Counts recorded with the pinned environment. A failure here alone means that other package versions change the masks slightly."""
        self.assertEqual({k: self.row[k] for k in EXPECTED}, EXPECTED)

    def test_direct_calculation(self):
        """A plain loop over the overlapping tiles, on whole arrays, gives the same masks."""
        cortex = self.mask("structures", "Cortex")
        dz = DeepZoomGenerator(openslide.OpenSlide(str(self.image)), 1024, 256, False)
        level = dz.level_count - 1
        result = {k: np.zeros(cortex.shape, bool) for k in ("stain_decon", "red_green_filtering")}
        for col in range(dz.level_tiles[level][0]):
            for row in range(dz.level_tiles[level][1]):
                rgb = np.array(dz.get_tile(level, (col, row)))
                (x, y), _, (w, h) = dz.get_tile_coordinates(level, (col, row))
                c = cortex[y:y + h, x:x + w]
                if 3 * 255 * int(c.sum()) / (w * h) * 100 > 25:
                    result["stain_decon"][y:y + h, x:x + w] |= stain_deconvolution(rgb, c)
                    result["red_green_filtering"][y:y + h, x:x + w] |= red_minus_green(rgb, c)
        excluded = self.mask("structures", "Tubules") | self.mask("structures", "Glomeruli")
        for k, m in result.items():
            np.testing.assert_array_equal(m, self.mask(k, "before_exclusion"))
            np.testing.assert_array_equal(m & ~excluded, self.mask(k, "after_exclusion"))
            self.assertFalse((m & ~cortex).any())

    def test_run_modes_agree(self):
        """Several processes, the temporary file and a ready-made cortex mask do not change the result."""
        other = Path(self.tmp.name) / "other"
        for options in (dict(workers=3), dict(disk=True), dict(disk=True, workers=3)):
            self.assertEqual(process_one_image(self.image, CFG, offset_px=5, output=other, **options), self.row)
        self.assertFalse(list((other / "Fibrosis Reports").glob("*tmp*")))
        self.assertTrue(list((other / "Fibrosis Tile Cache" / "synthetic_A" / "sd_after_mask").glob("*.png")))
        outline = self.project / "Annotations" / "Cortex" / "synthetic_A.geojson"
        mask = self.project / "Masks" / "Cortex" / "synthetic_A.tiff"
        mask.parent.mkdir(parents=True)
        mask.write_bytes((self.out / "Fibrosis Masks" / "structures" / "Cortex" / "synthetic_A.tiff").read_bytes())
        with self.assertRaises(FileExistsError):
            process_one_image(self.image, CFG, output=other)
        text = outline.read_text()
        outline.unlink()
        try:
            self.assertEqual(process_one_image(self.image, CFG, offset_px=5, output=other), self.row)
        finally:
            outline.write_text(text)
            mask.unlink()

    def test_calibration(self):
        """Each slide has its own pixel size, which changes areas but not percentages."""
        a, b = self.row, process_one_image(self.project / "Images" / "synthetic_B.tiff", CFG, output=self.out, save_masks=False)
        self.assertAlmostEqual(a["mpp_x_um"], .25, 4)
        self.assertAlmostEqual(b["mpp_x_um"], .5, 4)
        self.assertAlmostEqual(b["cortex_area_mm2"], b["cortex_px"] * b["mpp_x_um"] * b["mpp_y_um"] / 1e6)
        c = process_one_image(self.image, CFG, output=self.out, save_masks=False, mpp=1)
        self.assertEqual((c["sd_after"], c["rg_after"]), (a["sd_after"], a["rg_after"]))
        self.assertAlmostEqual(c["cortex_area_mm2"], c["cortex_px"] / 1e6)

    def test_offset(self):
        for m in ("sd", "rg"):
            self.assertLess(self.row[f"{m}_after"], self.row[f"{m}_after_offset"])
            self.assertLess(self.row[f"{m}_after_offset"], self.row[f"{m}_before"])
        g = [dict(type="Polygon", coordinates=[square(0, 0, 40, 40)]), dict(type="Polygon", coordinates=[square(0, 0, 6, 6)])]
        moved, kept = offset_inwards(g, 5)
        self.assertEqual(kept, 1)
        self.assertEqual(np.ptp(np.array(moved[0]["coordinates"][0]), axis=0).tolist(), [30, 30])
        self.assertEqual(np.ptp(np.array(moved[1]["coordinates"][0]), axis=0).tolist(), [6, 6])

    def test_rasterise(self):
        """Holes are left out, a hole does not erase another polygon, and outlines may cross the slide border."""
        codes = np.zeros((60, 60), np.uint8)
        rasterise([dict(type="Polygon", coordinates=[square(35, 35, 40, 40)]), dict(type="Polygon", coordinates=[square(20, 20, 50, 50), square(30, 30, 45, 45)]),
                   dict(type="MultiPolygon", coordinates=[[square(-10, -10, 4, 4)]])], codes, 4)
        self.assertEqual([codes[37, 37], codes[32, 32], codes[25, 25], codes[0, 0], codes[5, 5]], [4, 0, 4, 4, 0])

    def test_small_objects(self):
        m = np.zeros((60, 60), np.uint8)
        cv2.rectangle(m, (5, 5), (14, 14), 1, -1)   # contour area 81
        cv2.rectangle(m, (30, 30), (40, 40), 1, -1)  # contour area 100
        self.assertEqual(remove_small(m, 100).sum(), 121)


class Statistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        make_synthetic_data.make_tables(root)
        cls.d = FibrosisStatistics.load(root / "synthetic_estimates.csv", root / "synthetic_reference.csv", CONFIG["statistics"])
        cls.T = FibrosisStatistics.run(cls.d, CONFIG["statistics"], root / "out")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_against_direct_calculation(self):
        d, a = self.d, self.T["point_counting_agreement"].set_index("condition").loc["sd_after"]
        x = d.sd_after - d.reference
        self.assertAlmostEqual(a.mean_signed_difference, x.mean())
        self.assertAlmostEqual(a.loa_high - a.loa_low, 2 * 1.96 * x.std())
        self.assertAlmostEqual(a.root_mean_squared_error, (x ** 2).mean() ** .5)
        self.assertAlmostEqual(self.T["paired_tests"].p[0], stats.ttest_rel(d.sd_before, d.rg_before).pvalue)
        b = self.T["exploratory_exclusion_effects"]
        self.assertAlmostEqual(b.before[0], stats.spearmanr(d.sd_before, d.reference).statistic)
        self.assertTrue((b.ci95_low <= b.change).all() and (b.change <= b.ci95_high).all())

    def test_figures(self):
        """All files are written, every value is drawn, and no point lies outside the axes, also for another number of biopsies."""
        out = Path(self.tmp.name) / "figures"
        names = FibrosisFigures.run(self.d, CONFIG["statistics"], out, dpi=50)
        self.assertEqual(sorted(f.name for f in out.iterdir()), sorted(f"{n}.{e}" for n in names for e in ("png", "pdf", "svg")))
        self.assertEqual(len(names), 4)
        d = self.d.sort_values(["grade_code", "reference"]).iloc[[0, 1, 2, 4, 5, 8, 9, 12, 13, 14]].reset_index(drop=True)
        d["rg_before"] += 40  # beyond the published axis limits
        bars = [b.get_height() for c in figures.figure3(d, CONFIG["statistics"]["grades"], out / "F3", 50)["per_biopsy"].containers for b in c]
        np.testing.assert_allclose(bars, d[st.CONDITIONS].to_numpy().T.ravel())
        panels = figures.figure4(d, out / "F4", 50)
        for ax in panels.values():
            points = np.vstack([c.get_offsets() for c in ax.collections])
            self.assertEqual(len(points), 20)
            for v, (lo, hi) in zip(points.T, (ax.get_xlim(), ax.get_ylim())):
                self.assertTrue((v >= lo).all() and (v <= hi).all())

    def test_adults_only(self):
        c = self.T["clinical_correlations"]
        self.assertEqual(sorted(set(zip(c.variable, c.role, c.n))), [("creatinine_umol_l", "primary", 16), ("egfr_ckdepi2021", "primary", 15), ("egfr_ckdepi2021", "sensitivity", 16)])

    def test_egfr(self):
        """At creatinine = kappa and age 0 the equation gives its constant."""
        self.assertAlmostEqual(st.egfr_ckd_epi_2021(.9 * 88.4, 0, "M"), 142)
        self.assertAlmostEqual(st.egfr_ckd_epi_2021(.7 * 88.4, 0, "F"), 142 * 1.012)

    def test_grade_order_is_ordinal(self):
        self.assertEqual(self.d.groupby("grade").grade_code.first().to_dict(), dict(Minimal=0, Mild=1, Moderate=2, Severe=3))


if __name__ == "__main__":
    unittest.main()
