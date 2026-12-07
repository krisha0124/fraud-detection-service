import numpy as np
import pandas as pd

from fraud.drift import DriftMonitor, build_reference, psi


def _frame(rng, n, shift=0.0):
    return pd.DataFrame({"a": rng.normal(shift, 1, n), "b": rng.normal(0, 1, n)})


def test_psi_identical_is_zero():
    assert psi([0.25] * 4, [0.25] * 4) == 0.0


def test_monitor_needs_minimum_samples():
    rng = np.random.default_rng(0)
    mon = DriftMonitor(build_reference(_frame(rng, 5000)), min_samples=100)
    mon.observe(_frame(rng, 50))
    assert mon.report()["status"] == "insufficient_data"


def test_stable_traffic_is_stable():
    rng = np.random.default_rng(1)
    mon = DriftMonitor(build_reference(_frame(rng, 20000)), min_samples=100)
    mon.observe(_frame(rng, 2000))
    report = mon.report()
    assert report["status"] == "stable" and report["drifted_features"] == []


def test_shift_detected_on_right_feature():
    rng = np.random.default_rng(2)
    mon = DriftMonitor(build_reference(_frame(rng, 20000)), min_samples=100)
    mon.observe(_frame(rng, 2000, shift=1.5))
    report = mon.report()
    assert report["status"] == "major"
    assert report["drifted_features"] == ["a"]
    assert report["features"]["b"]["level"] == "stable"


def test_window_is_bounded():
    rng = np.random.default_rng(3)
    mon = DriftMonitor(build_reference(_frame(rng, 1000)), window=500, min_samples=10)
    mon.observe(_frame(rng, 2000))
    assert mon.report()["samples"] == 500
