"""Tests for bench-grounded checks.

Each test mirrors a real failure from wetlab-failure-eval.
"""

import hashlib
import tempfile
from pathlib import Path

from labcheck.checks.bench import (
    circular_validation,
    denominator_provenance,
    file_integrity,
    perfect_metric,
    prevalence_blind_metric,
    row_count_conservation,
    sentinel_collision,
    unsourced_threshold,
)
from labcheck.core import Status


# --- perfect_metric (#04 auc-one-point-zero) ---

class TestPerfectMetric:
    def test_pass(self):
        v = perfect_metric({"metrics": {"AUC": 0.87, "accuracy": 0.82}})
        assert v.status == Status.PASS

    def test_fail_auc_one(self):
        """Real case: label leakage through DAB channel gave AUC=1.000."""
        v = perfect_metric({"metrics": {"AUC": 1.000, "accuracy": 0.95}})
        assert v.status == Status.FAIL
        assert "leakage" in v.message.lower()

    def test_fail_zero(self):
        v = perfect_metric({"metrics": {"loss": 0.0}})
        assert v.status == Status.FAIL

    def test_skipped(self):
        v = perfect_metric({})
        assert v.status == Status.SKIPPED


# --- prevalence_blind_metric (#05 auc-versus-precision) ---

class TestPrevalenceBlindMetric:
    def test_pass_balanced(self):
        v = prevalence_blind_metric({
            "prevalence": 0.45,
            "metrics": {"AUC": 0.87},
        })
        assert v.status == Status.PASS

    def test_fail_imbalanced_auc_only(self):
        """Real case: 11% prevalence, AUC 0.87, precision was 0.14."""
        v = prevalence_blind_metric({
            "prevalence": 0.11,
            "metrics": {"AUC": 0.869},
        })
        assert v.status == Status.FAIL
        assert "precision" in v.message.lower()

    def test_warning_imbalanced_with_precision(self):
        v = prevalence_blind_metric({
            "prevalence": 0.11,
            "metrics": {"AUC": 0.87, "precision": 0.14},
        })
        assert v.status == Status.WARNING

    def test_skipped(self):
        v = prevalence_blind_metric({"metrics": {"AUC": 0.9}})
        assert v.status == Status.SKIPPED


# --- sentinel_collision (#09 na-sentinel-collision) ---

class TestSentinelCollision:
    def test_pass(self):
        v = sentinel_collision({"status_values": ["excluded", "measured", "below_bg"]})
        assert v.status == Status.PASS

    def test_fail_na(self):
        """Real case: 'NA' status coerced to null by pandas, dropping rows."""
        v = sentinel_collision({"status_values": ["measured", "NA", "excluded"]})
        assert v.status == Status.FAIL
        assert "NA" in str(v.details["collisions"])

    def test_fail_in_columns(self):
        v = sentinel_collision({
            "column_values": {"outcome": ["positive", "null", "negative"]},
        })
        assert v.status == Status.FAIL

    def test_skipped(self):
        v = sentinel_collision({})
        assert v.status == Status.SKIPPED


# --- denominator_provenance (#03 merged-membranes) ---

class TestDenominatorProvenance:
    def test_pass(self):
        v = denominator_provenance({
            "ratios": [
                {"name": "CDK1/GAPDH", "numerator_unit": "membrane_A", "denominator_unit": "membrane_A"},
                {"name": "pCDK1/GAPDH", "numerator_unit": "membrane_B", "denominator_unit": "membrane_B"},
            ],
        })
        assert v.status == Status.PASS

    def test_fail_crossed(self):
        """Real case: loading control from membrane A used for target on membrane B."""
        v = denominator_provenance({
            "ratios": [
                {"name": "CDK1/GAPDH", "numerator_unit": "membrane_A", "denominator_unit": "membrane_B"},
            ],
        })
        assert v.status == Status.FAIL
        assert "boundaries" in v.message

    def test_skipped(self):
        v = denominator_provenance({})
        assert v.status == Status.SKIPPED


# --- row_count_conservation (#07, #09) ---

class TestRowCountConservation:
    def test_pass(self):
        v = row_count_conservation({
            "input_row_count": 100,
            "output_row_count": 95,
            "expected_exclusions": 5,
        })
        assert v.status == Status.PASS

    def test_fail_silent_loss(self):
        """Real case: NA sentinel dropped rows silently."""
        v = row_count_conservation({
            "input_row_count": 100,
            "output_row_count": 87,
            "expected_exclusions": 0,
        })
        assert v.status == Status.FAIL
        assert "13" in v.message

    def test_pass_no_exclusions(self):
        v = row_count_conservation({
            "input_row_count": 50,
            "output_row_count": 50,
        })
        assert v.status == Status.PASS


# --- file_integrity (#10 resaved-workbook) ---

class TestFileIntegrity:
    def test_pass(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            content = b"col1,col2\n1,2\n3,4\n"
            f.write(content)
            f.flush()
            expected = hashlib.sha256(content).hexdigest()
            v = file_integrity({"file_path": f.name, "expected_hash": expected})
        assert v.status == Status.PASS
        Path(f.name).unlink()

    def test_fail_modified(self):
        """Real case: workbook re-saved by Excel, size changed, numbers identical."""
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as f:
            f.write(b"original content")
            f.flush()
            v = file_integrity({
                "file_path": f.name,
                "expected_hash": "0000000000000000000000000000000000000000000000000000000000000000",
            })
        assert v.status == Status.FAIL
        assert "modified" in v.message.lower()
        Path(f.name).unlink()

    def test_error_missing(self):
        v = file_integrity({
            "file_path": "/nonexistent/file.csv",
            "expected_hash": "abc",
        })
        assert v.status == Status.ERROR


# --- unsourced_threshold (#11 claim-of-agreement) ---

class TestUnsourcedThreshold:
    def test_pass(self):
        v = unsourced_threshold({
            "thresholds": [
                {"name": "loading_control_range", "value": "0.6-1.6", "source": "protocol v3, section 4.2"},
                {"name": "direction_cutoff", "value": "1.25", "source": "PI instruction 2026-12-08"},
            ],
        })
        assert v.status == Status.PASS

    def test_fail(self):
        """Real case: thresholds encoded with 'plan agreed' but no traceable approval."""
        v = unsourced_threshold({
            "thresholds": [
                {"name": "loading_control_range", "value": "0.6-1.6", "source": ""},
                {"name": "direction_cutoff", "value": "1.25", "source": "default"},
            ],
        })
        assert v.status == Status.FAIL
        assert "traceable" in v.message.lower()

    def test_skipped(self):
        v = unsourced_threshold({})
        assert v.status == Status.SKIPPED


# --- circular_validation (#12 circular-sanity-check) ---

class TestCircularValidation:
    def test_pass(self):
        v = circular_validation({
            "validations": [
                {
                    "name": "box_placement",
                    "reference_source": "raw_scan_registration",
                    "target_source": "pipeline_detection",
                },
            ],
        })
        assert v.status == Status.PASS

    def test_fail_same_source(self):
        """Real case: box placement validated against pipeline's own band detection."""
        v = circular_validation({
            "validations": [
                {
                    "name": "box_placement",
                    "reference_source": "pipeline_detection",
                    "target_source": "pipeline_detection",
                },
            ],
        })
        assert v.status == Status.FAIL
        assert "circular" in v.message.lower()

    def test_fail_self_keyword(self):
        v = circular_validation({
            "validations": [
                {
                    "name": "calibration",
                    "reference_source": "same pipeline output",
                    "target_source": "model_prediction",
                },
            ],
        })
        assert v.status == Status.FAIL

    def test_skipped(self):
        v = circular_validation({})
        assert v.status == Status.SKIPPED
