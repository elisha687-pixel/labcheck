"""Tests for methodology checks."""

import numpy as np

from labcheck.checks.methodology import (
    batch_effect,
    overfit_gap,
    patient_leakage,
    train_test_leakage,
)
from labcheck.core import Status


# --- train_test_leakage ---

class TestTrainTestLeakage:
    def test_pass(self):
        v = train_test_leakage({
            "train_samples": ["S1", "S2", "S3"],
            "test_samples": ["S4", "S5"],
        })
        assert v.status == Status.PASS

    def test_fail(self):
        v = train_test_leakage({
            "train_samples": ["S1", "S2", "S3"],
            "test_samples": ["S3", "S4"],
        })
        assert v.status == Status.FAIL
        assert "S3" in v.details["overlap"]

    def test_skipped(self):
        v = train_test_leakage({})
        assert v.status == Status.SKIPPED


# --- patient_leakage ---

class TestPatientLeakage:
    def test_pass(self):
        v = patient_leakage({
            "train_samples": ["S1a", "S1b", "S2a"],
            "test_samples": ["S3a", "S4a"],
            "sample_to_patient": {
                "S1a": "P1", "S1b": "P1", "S2a": "P2",
                "S3a": "P3", "S4a": "P4",
            },
        })
        assert v.status == Status.PASS

    def test_fail(self):
        v = patient_leakage({
            "train_samples": ["S1a", "S2a"],
            "test_samples": ["S1b", "S3a"],
            "sample_to_patient": {
                "S1a": "P1", "S1b": "P1",
                "S2a": "P2", "S3a": "P3",
            },
        })
        assert v.status == Status.FAIL
        assert "P1" in v.details["overlap"]


# --- batch_effect ---

class TestBatchEffect:
    def test_pass_no_batch_signal(self):
        rng = np.random.default_rng(42)
        m = rng.normal(size=(20, 50))
        v = batch_effect({
            "matrix": m,
            "batch": ["A"] * 10 + ["B"] * 10,
        })
        assert v.status in (Status.PASS, Status.WARNING)

    def test_fail_strong_batch(self):
        rng = np.random.default_rng(42)
        m = np.vstack([
            rng.normal(loc=10, size=(10, 50)),
            rng.normal(loc=-10, size=(10, 50)),
        ])
        v = batch_effect({
            "matrix": m,
            "batch": ["A"] * 10 + ["B"] * 10,
        })
        assert v.status == Status.FAIL

    def test_skipped_no_labels(self):
        v = batch_effect({"matrix": np.ones((5, 5))})
        assert v.status == Status.SKIPPED


# --- overfit_gap ---

class TestOverfitGap:
    def test_pass(self):
        v = overfit_gap({
            "train_metric": 0.90,
            "test_metric": 0.85,
            "metric_name": "AUC",
        })
        assert v.status == Status.PASS

    def test_fail(self):
        v = overfit_gap({
            "train_metric": 0.99,
            "test_metric": 0.65,
            "metric_name": "AUC",
        })
        assert v.status == Status.FAIL

    def test_skipped(self):
        v = overfit_gap({})
        assert v.status == Status.SKIPPED
