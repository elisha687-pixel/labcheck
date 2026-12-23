"""Methodology checks for ML-driven analyses.

Catches data leakage, batch effects, and overfitting signals — the
failures that make a biomarker look validated when it is not.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from labcheck.core import Status, Verdict, check


@check(
    name="train_test_leakage",
    failure_mode=(
        "Same patient in both train and test splits. Inflates performance "
        "metrics and produces biomarkers that do not generalise. This is "
        "the single most common methodological error in AI biomarker papers."
    ),
)
def train_test_leakage(data: dict[str, Any], **kw: Any) -> Verdict:
    train_ids = set(data.get("train_samples", []))
    test_ids = set(data.get("test_samples", []))
    if not train_ids or not test_ids:
        return Verdict(
            status=Status.SKIPPED,
            check_name="train_test_leakage",
            message="No train/test split provided.",
        )
    overlap = train_ids & test_ids
    if overlap:
        return Verdict(
            status=Status.FAIL,
            check_name="train_test_leakage",
            message=(
                f"{len(overlap)} sample(s) appear in both train and test: "
                f"{sorted(overlap)[:10]}."
            ),
            details={"overlap": sorted(overlap), "n_overlap": len(overlap)},
        )
    return Verdict(
        status=Status.PASS,
        check_name="train_test_leakage",
        message=f"No overlap between train ({len(train_ids)}) and test ({len(test_ids)}).",
    )


@check(
    name="patient_leakage",
    failure_mode=(
        "Multiple samples from the same patient split across train and test. "
        "Even without exact ID overlap, correlated samples (same patient, "
        "different timepoints or tissue sites) leak information."
    ),
)
def patient_leakage(data: dict[str, Any], **kw: Any) -> Verdict:
    sample_to_patient: dict[str, str] | None = data.get("sample_to_patient")
    train_ids = data.get("train_samples", [])
    test_ids = data.get("test_samples", [])
    if not sample_to_patient or not train_ids or not test_ids:
        return Verdict(
            status=Status.SKIPPED,
            check_name="patient_leakage",
            message="No patient mapping or train/test split provided.",
        )
    train_patients = {sample_to_patient.get(s, s) for s in train_ids}
    test_patients = {sample_to_patient.get(s, s) for s in test_ids}
    overlap = train_patients & test_patients
    if overlap:
        return Verdict(
            status=Status.FAIL,
            check_name="patient_leakage",
            message=(
                f"{len(overlap)} patient(s) have samples in both train and test: "
                f"{sorted(overlap)[:10]}."
            ),
            details={"overlap": sorted(overlap), "n_overlap": len(overlap)},
        )
    return Verdict(
        status=Status.PASS,
        check_name="patient_leakage",
        message=(
            f"No patient overlap. {len(train_patients)} train patients, "
            f"{len(test_patients)} test patients."
        ),
    )


@check(
    name="batch_effect",
    failure_mode=(
        "If the first principal component separates batches (processing dates, "
        "sites, sequencing runs) rather than biology, the signal is technical. "
        "Any biomarker from this data is a batch marker, not a disease marker."
    ),
)
def batch_effect(data: dict[str, Any], *, variance_threshold: float = 0.3, **kw: Any) -> Verdict:
    batch_labels: list[str] | None = data.get("batch")
    if not batch_labels:
        return Verdict(
            status=Status.SKIPPED,
            check_name="batch_effect",
            message="No batch labels provided.",
        )
    m = np.asarray(data["matrix"], dtype=float)
    if data.get("orientation") == "genes_x_samples":
        m = m.T
    finite_cols = np.all(np.isfinite(m), axis=0)
    m_clean = m[:, finite_cols]
    if m_clean.shape[1] < 2:
        return Verdict(
            status=Status.ERROR,
            check_name="batch_effect",
            message="Too few finite features for PCA.",
        )
    centered = m_clean - np.nanmean(m_clean, axis=0)
    try:
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return Verdict(
            status=Status.ERROR,
            check_name="batch_effect",
            message="SVD failed.",
        )
    pc1 = centered @ vt[0]
    var_explained = (s[0] ** 2) / np.sum(s**2)

    unique_batches = sorted(set(batch_labels))
    if len(unique_batches) < 2:
        return Verdict(
            status=Status.SKIPPED,
            check_name="batch_effect",
            message="Only one batch. Cannot check.",
        )
    # Compute between-batch variance fraction on PC1
    batch_arrays = {b: [] for b in unique_batches}
    for i, b in enumerate(batch_labels):
        batch_arrays[b].append(pc1[i])
    grand_mean = np.mean(pc1)
    ss_between = sum(
        len(vals) * (np.mean(vals) - grand_mean) ** 2
        for vals in batch_arrays.values()
    )
    ss_total = np.sum((pc1 - grand_mean) ** 2)
    batch_r2 = ss_between / ss_total if ss_total > 0 else 0.0

    if batch_r2 > variance_threshold:
        return Verdict(
            status=Status.FAIL,
            check_name="batch_effect",
            message=(
                f"PC1 ({var_explained:.0%} variance) separates batches "
                f"(R² = {batch_r2:.2f}, threshold {variance_threshold}). "
                f"Technical variation dominates."
            ),
            details={
                "pc1_var_explained": float(var_explained),
                "batch_r2": float(batch_r2),
                "n_batches": len(unique_batches),
            },
        )
    return Verdict(
        status=Status.PASS,
        check_name="batch_effect",
        message=f"Batch explains {batch_r2:.0%} of PC1 variance (threshold {variance_threshold}).",
        details={
            "pc1_var_explained": float(var_explained),
            "batch_r2": float(batch_r2),
        },
    )


@check(
    name="overfit_gap",
    failure_mode=(
        "Train AUC 0.99, test AUC 0.65. The model memorised the training "
        "data. AI papers routinely report only test metrics, hiding the gap. "
        "A large train/test performance gap means the biomarker does not "
        "generalise."
    ),
)
def overfit_gap(
    data: dict[str, Any], *, max_gap: float = 0.15, **kw: Any,
) -> Verdict:
    train_metric = data.get("train_metric")
    test_metric = data.get("test_metric")
    metric_name = data.get("metric_name", "metric")
    if train_metric is None or test_metric is None:
        return Verdict(
            status=Status.SKIPPED,
            check_name="overfit_gap",
            message="No train/test metrics provided.",
        )
    gap = float(train_metric) - float(test_metric)
    if gap > max_gap:
        return Verdict(
            status=Status.FAIL,
            check_name="overfit_gap",
            message=(
                f"Train {metric_name} ({train_metric:.3f}) exceeds test "
                f"({test_metric:.3f}) by {gap:.3f}. Threshold: {max_gap}. "
                f"Likely overfitting."
            ),
            details={"train": train_metric, "test": test_metric, "gap": gap},
        )
    return Verdict(
        status=Status.PASS,
        check_name="overfit_gap",
        message=f"Train/test {metric_name} gap: {gap:.3f} (≤ {max_gap}).",
        details={"train": train_metric, "test": test_metric, "gap": gap},
    )
