"""Tests for gene expression checks."""

import numpy as np
import pytest

from labcheck.checks.expression import (
    duplicate_samples,
    expression_range,
    feature_sample_ratio,
    housekeeping_stability,
    mitochondrial_fraction,
    nan_fraction,
    sex_chromosome_consistency,
)
from labcheck.core import Status


def _make_data(matrix, genes=None, unit="log2_tpm", **extra):
    n_genes = np.asarray(matrix).shape[1] if np.asarray(matrix).ndim == 2 else 10
    if genes is None:
        genes = [f"GENE{i}" for i in range(n_genes)]
    n_samples = np.asarray(matrix).shape[0] if np.asarray(matrix).ndim == 2 else 1
    samples = [f"S{i}" for i in range(n_samples)]
    return {"matrix": matrix, "genes": genes, "unit": unit, "samples": samples, **extra}


# --- expression_range ---

class TestExpressionRange:
    def test_pass(self):
        m = np.random.uniform(0, 15, (10, 100))
        v = expression_range(_make_data(m))
        assert v.status == Status.PASS

    def test_fail_above(self):
        m = np.array([[500.0, 1.0, 2.0]])
        v = expression_range(_make_data(m, genes=["A", "B", "C"]))
        assert v.status == Status.FAIL
        assert v.details["n_above"] == 1

    def test_fail_below_counts(self):
        m = np.array([[-1.0, 10.0, 20.0]])
        v = expression_range(_make_data(m, genes=["A", "B", "C"], unit="counts"))
        assert v.status == Status.FAIL
        assert v.details["n_below"] == 1

    def test_unknown_unit(self):
        m = np.array([[1.0]])
        v = expression_range(_make_data(m, genes=["A"], unit="widgets"))
        assert v.status == Status.ERROR

    def test_all_nan(self):
        m = np.array([[np.nan, np.nan]])
        v = expression_range(_make_data(m, genes=["A", "B"]))
        assert v.status == Status.FAIL


# --- nan_fraction ---

class TestNanFraction:
    def test_pass(self):
        m = np.ones((5, 5))
        v = nan_fraction(_make_data(m))
        assert v.status == Status.PASS

    def test_warning(self):
        m = np.ones((10, 10))
        m[0, 0] = np.nan
        v = nan_fraction(_make_data(m))
        assert v.status == Status.WARNING

    def test_fail(self):
        m = np.full((10, 10), np.nan)
        m[0, 0] = 1.0
        v = nan_fraction(_make_data(m))
        assert v.status == Status.FAIL


# --- housekeeping_stability ---

class TestHousekeepingStability:
    def test_pass(self):
        genes = ["ACTB", "GAPDH", "B2M", "HPRT1", "OTHER1", "OTHER2"]
        m = np.array([
            [10.0, 10.1, 9.9, 10.0, 1.0, 20.0],
            [10.1, 10.0, 10.0, 9.9, 2.0, 18.0],
            [9.9, 9.9, 10.1, 10.1, 3.0, 22.0],
        ])
        v = housekeeping_stability(_make_data(m, genes=genes))
        assert v.status == Status.PASS

    def test_fail_unstable(self):
        genes = ["ACTB", "GAPDH", "B2M", "HPRT1"]
        m = np.array([
            [1.0, 100.0, 10.0, 10.0],
            [100.0, 1.0, 10.0, 10.0],
            [50.0, 50.0, 10.0, 10.0],
        ])
        v = housekeeping_stability(_make_data(m, genes=genes))
        assert v.status == Status.FAIL

    def test_too_few_hk(self):
        genes = ["ACTB", "RANDOMGENE"]
        m = np.array([[10.0, 1.0], [10.0, 2.0]])
        v = housekeeping_stability(_make_data(m, genes=genes))
        assert v.status == Status.WARNING


# --- sex_chromosome_consistency ---

class TestSexChromosomeConsistency:
    def test_pass(self):
        genes = ["XIST", "SRY", "OTHER"]
        m = np.array([
            [15.0, 0.0, 5.0],  # F: high XIST, no SRY
            [0.0, 8.0, 5.0],   # M: low XIST, SRY present
        ])
        v = sex_chromosome_consistency(_make_data(
            m, genes=genes, sex={"S0": "F", "S1": "M"},
        ))
        assert v.status == Status.PASS

    def test_fail_swap(self):
        genes = ["XIST", "SRY", "OTHER"]
        m = np.array([
            [15.0, 0.0, 5.0],  # labelled M but XIST high
            [0.0, 8.0, 5.0],   # labelled F but SRY present
        ])
        v = sex_chromosome_consistency(_make_data(
            m, genes=genes, sex={"S0": "M", "S1": "F"},
        ))
        assert v.status == Status.FAIL

    def test_skipped_no_metadata(self):
        v = sex_chromosome_consistency(_make_data(np.ones((2, 3)), genes=["A", "B", "C"]))
        assert v.status == Status.SKIPPED


# --- mitochondrial_fraction ---

class TestMitochondrialFraction:
    def test_pass(self):
        genes = ["MT-CO1", "ACTB", "TP53"]
        m = np.array([
            [1.0, 50.0, 50.0],
            [2.0, 48.0, 48.0],
        ])
        v = mitochondrial_fraction(_make_data(m, genes=genes, unit="counts"))
        assert v.status == Status.PASS

    def test_fail_high_mt(self):
        genes = ["MT-CO1", "MT-ND1", "ACTB"]
        m = np.array([
            [40.0, 40.0, 20.0],  # 80% MT
            [45.0, 45.0, 10.0],  # 90% MT
        ])
        v = mitochondrial_fraction(_make_data(m, genes=genes, unit="counts"))
        assert v.status == Status.FAIL


# --- duplicate_samples ---

class TestDuplicateSamples:
    def test_pass(self):
        rng = np.random.default_rng(42)
        m = rng.normal(size=(5, 50))
        v = duplicate_samples(_make_data(m))
        assert v.status == Status.PASS

    def test_fail_exact_dups(self):
        row = np.arange(50, dtype=float)
        m = np.vstack([row, row, row + 100])
        v = duplicate_samples(_make_data(m))
        assert v.status == Status.FAIL


# --- feature_sample_ratio ---

class TestFeatureSampleRatio:
    def test_pass(self):
        m = np.ones((100, 50))
        v = feature_sample_ratio(_make_data(m))
        assert v.status == Status.PASS

    def test_warning(self):
        m = np.ones((10, 200))
        v = feature_sample_ratio(_make_data(m))
        assert v.status == Status.WARNING

    def test_fail(self):
        m = np.ones((5, 20000))
        v = feature_sample_ratio(_make_data(m))
        assert v.status == Status.FAIL
        assert "Overfitting" in v.message
