"""End-to-end pipeline test.

Simulates checking an AI-generated gene expression dataset with all
checks composed into a single pipeline.
"""

import numpy as np

from labcheck.checks.expression import (
    duplicate_samples,
    expression_range,
    feature_sample_ratio,
    housekeeping_stability,
    mitochondrial_fraction,
    nan_fraction,
    sex_chromosome_consistency,
)
from labcheck.checks.gene_id import (
    duplicate_genes,
    excel_date_corruption,
    gene_symbol_format,
)
from labcheck.checks.methodology import (
    batch_effect,
    overfit_gap,
    patient_leakage,
    train_test_leakage,
)
from labcheck.core import Pipeline, Status


def _build_pipeline() -> Pipeline:
    return Pipeline(
        checks=[
            gene_symbol_format,
            excel_date_corruption,
            duplicate_genes,
            expression_range,
            nan_fraction,
            housekeeping_stability,
            sex_chromosome_consistency,
            mitochondrial_fraction,
            duplicate_samples,
            feature_sample_ratio,
            train_test_leakage,
            patient_leakage,
            batch_effect,
            overfit_gap,
        ],
        fail_closed=True,
    )


def test_clean_dataset_passes():
    """A well-formed dataset should pass all checks."""
    rng = np.random.default_rng(123)
    genes = [
        "ACTB", "GAPDH", "B2M", "HPRT1", "BRAF", "TP53", "EGFR",
        "MYC", "PTEN", "RB1", "XIST", "SRY", "MT-CO1", "CDH1", "VIM",
    ]
    n_samples = 30
    # Stable housekeeping, variable others
    m = rng.normal(loc=8.0, scale=0.3, size=(n_samples, len(genes)))
    m[:, 4:10] = rng.normal(loc=5.0, scale=2.0, size=(n_samples, 6))
    # Female samples: high XIST, no SRY
    m[:15, 10] = 12.0  # XIST
    m[:15, 11] = 0.0   # SRY
    # Male samples: low XIST, present SRY
    m[15:, 10] = 0.1
    m[15:, 11] = 6.0
    # Low MT
    m[:, 12] = rng.normal(0.5, 0.1, n_samples)

    samples = [f"S{i}" for i in range(n_samples)]
    sex = {f"S{i}": "F" for i in range(15)}
    sex.update({f"S{i}": "M" for i in range(15, 30)})

    data = {
        "matrix": m,
        "genes": genes,
        "samples": samples,
        "unit": "log2_tpm",
        "sex": sex,
        "train_samples": samples[:20],
        "test_samples": samples[20:],
        "batch": list(rng.choice(["batch_A", "batch_B"], n_samples)),
        "train_metric": 0.88,
        "test_metric": 0.82,
        "metric_name": "AUC",
    }

    pipe = _build_pipeline()
    result = pipe.run(data)

    for v in result.verdicts:
        assert v.status != Status.FAIL, f"{v.check_name} failed: {v.message}"
    assert result.passed


def test_bad_dataset_caught():
    """A dataset with multiple problems should fail with specific verdicts."""
    genes = [
        "ACTB", "1-Mar", "BRAF", "BRAF", "tp53 oops",
        "GAPDH", "B2M", "MT-CO1", "MT-ND1", "XIST",
    ]
    # 3 samples, 10 genes (ratio 3.3:1 is fine, but other problems exist)
    m = np.array([
        [8.0, 8.0, 500.0, 5.0, 5.0, 8.0, 8.0, 40.0, 40.0, 12.0],  # range fail (500), high MT
        [8.0, 8.0, 5.0, 5.0, 5.0, 8.0, 8.0, 40.0, 40.0, 0.0],
        [8.0, 8.0, 5.0, 5.0, 5.0, 8.0, 8.0, 40.0, 40.0, 0.0],
    ])
    data = {
        "matrix": m,
        "genes": genes,
        "samples": ["S0", "S1", "S2"],
        "unit": "log2_tpm",
        "train_samples": ["S0", "S1"],
        "test_samples": ["S1", "S2"],  # S1 leaked
        "train_metric": 0.99,
        "test_metric": 0.60,
        "metric_name": "AUC",
    }

    pipe = _build_pipeline()
    result = pipe.run(data)

    assert not result.passed

    failed_names = {v.check_name for v in result.failures}
    assert "gene_symbol_format" in failed_names      # "tp53 oops"
    assert "excel_date_corruption" in failed_names    # "1-Mar"
    assert "duplicate_genes" in failed_names          # BRAF twice
    assert "expression_range" in failed_names         # 500.0
    assert "train_test_leakage" in failed_names       # S1 in both
    assert "overfit_gap" in failed_names              # 0.99 vs 0.60
