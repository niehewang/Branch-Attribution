"""Small CPU checks. No archive download."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import asymptotic
import exact
import labels
import models
import probes


class AttributionTests(unittest.TestCase):
    def test_linear_program(self):
        exact.selftest()

    def test_discrete_spectra(self):
        asymptotic.self_test()

    def test_votes_ties_and_controls(self):
        models.test(data=False)

    def test_selection_and_panel(self):
        probes.test()

    def test_label_scores(self):
        labels.test()
