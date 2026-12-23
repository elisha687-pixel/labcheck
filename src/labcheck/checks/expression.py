"""Gene expression sanity checks.

Each check prevents a specific, documented failure mode.
Input: a dict with keys described per check. Typically:
  - "matrix": 2D array-like (samples × genes) or (genes × samples)
  - "genes": list of gene symbol strings
  - "samples": list of sample ID strings
  - "unit": str, one of the keys in EXPRESSION_RANGES
  - "sex": optional dict mapping sample_id → "M"/"F"
  - "orientation": "samples_x_genes" or "genes_x_samples"
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from labcheck.core import Status, Verdict, check
from labcheck.registries.expression import (
    EXPRESSION_RANGES,
    HOUSEKEEPING_GENES,
    MITOCHONDRIAL_GENES,
    SEX_GENES,
)


def _get_matrix(data: dict[str, Any]) -> np.ndarray:
    m = np.asarray(data["matrix"], dtype=float)
    if data.get("orientation") == "genes_x_samples":
        m = m.T
    return m


@check(
    name="expression_range",
    failure_mode=(
        "AI hallucinates expression values outside biological range. "
        "A log2-TPM of 500 or a negative count is not a measurement — "
        "it is a generation artefact."
    ),
)
def expression_range(data: dict[str, Any], **kw: Any) -> Verdict:
    unit = data.get("unit", "").lower()
    if unit not in EXPRESSION_RANGES:
        return Verdict(
            status=Status.ERROR,
            check_name="expression_range",
            message=f"Unknown unit '{unit}'. Supported: {sorted(EXPRESSION_RANGES)}",
        )
    lo, hi = EXPRESSION_RANGES[unit]
    m = _get_matrix(data)
    finite = m[np.isfinite(m)]
    if finite.size == 0:
        return Verdict(
            status=Status.FAIL,
            check_name="expression_range",
            message="Matrix contains no finite values.",
        )
    vmin, vmax = float(finite.min()), float(finite.max())
    n_below = int(np.sum(finite < lo))
    n_above = int(np.sum(finite > hi))
    if n_below > 0 or n_above > 0:
        return Verdict(
            status=Status.FAIL,
            check_name="expression_range",
            message=(
                f"{n_below + n_above} values outside [{lo}, {hi}] for unit '{unit}'. "
                f"Range in data: [{vmin:.4g}, {vmax:.4g}]."
            ),
            details={"min": vmin, "max": vmax, "n_below": n_below, "n_above": n_above},
        )
    return Verdict(
        status=Status.PASS,
        check_name="expression_range",
        message=f"All values within [{lo}, {hi}] for unit '{unit}'.",
        details={"min": vmin, "max": vmax},
    )


@check(
    name="nan_fraction",
    failure_mode=(
        "AI-generated matrices sometimes contain NaN or Inf where real "
        "instruments produce zeros or low counts. A high NaN fraction "
        "means the data was not measured — it was interpolated or corrupted."
    ),
)
def nan_fraction(data: dict[str, Any], *, threshold: float = 0.05, **kw: Any) -> Verdict:
    m = _get_matrix(data)
    n_nan = int(np.sum(~np.isfinite(m)))
    total = m.size
    frac = n_nan / total if total > 0 else 0.0
    if frac > threshold:
        return Verdict(
            status=Status.FAIL,
            check_name="nan_fraction",
            message=f"{frac:.1%} non-finite values ({n_nan}/{total}). Threshold: {threshold:.1%}.",
            details={"nan_count": n_nan, "total": total, "fraction": frac},
        )
    if frac > 0:
        return Verdict(
            status=Status.WARNING,
            check_name="nan_fraction",
            message=f"{frac:.1%} non-finite values ({n_nan}/{total}).",
            details={"nan_count": n_nan, "total": total, "fraction": frac},
        )
    return Verdict(
        status=Status.PASS,
        check_name="nan_fraction",
        message="No non-finite values.",
    )


@check(
    name="housekeeping_stability",
    failure_mode=(
        "If housekeeping genes vary wildly across samples, normalisation "
        "failed or batch effects dominate the signal. Biology cannot be "
        "extracted from data where ACTB and GAPDH look like differentially "
        "expressed genes."
    ),
)
def housekeeping_stability(
    data: dict[str, Any], *, cv_threshold: float = 0.5, **kw: Any,
) -> Verdict:
    genes = [g.upper() for g in data["genes"]]
    m = _get_matrix(data)
    hk_indices = [i for i, g in enumerate(genes) if g in HOUSEKEEPING_GENES]
    if len(hk_indices) < 3:
        return Verdict(
            status=Status.WARNING,
            check_name="housekeeping_stability",
            message=f"Only {len(hk_indices)} housekeeping genes found. Need ≥3.",
            details={"found": [genes[i] for i in hk_indices]},
        )
    hk_data = m[:, hk_indices]
    means = np.nanmean(hk_data, axis=0)
    sds = np.nanstd(hk_data, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cvs = np.where(means != 0, sds / np.abs(means), np.inf)
    unstable = []
    for idx, cv_val in zip(hk_indices, cvs):
        if cv_val > cv_threshold:
            unstable.append((genes[idx], float(cv_val)))
    if unstable:
        return Verdict(
            status=Status.FAIL,
            check_name="housekeeping_stability",
            message=(
                f"{len(unstable)} housekeeping gene(s) have CV > {cv_threshold}: "
                f"{', '.join(f'{g} (CV={cv:.2f})' for g, cv in unstable[:5])}."
            ),
            details={"unstable": unstable},
        )
    return Verdict(
        status=Status.PASS,
        check_name="housekeeping_stability",
        message=f"All {len(hk_indices)} housekeeping genes stable (CV ≤ {cv_threshold}).",
        details={"n_checked": len(hk_indices), "max_cv": float(np.max(cvs))},
    )


@check(
    name="sex_chromosome_consistency",
    failure_mode=(
        "Sample swaps are propagated silently by AI pipelines. If XIST "
        "is highly expressed in a sample labelled male, or SRY is expressed "
        "in a sample labelled female, the labels are wrong and every "
        "downstream analysis is contaminated."
    ),
)
def sex_chromosome_consistency(data: dict[str, Any], **kw: Any) -> Verdict:
    sex_map: dict[str, str] | None = data.get("sex")
    if not sex_map:
        return Verdict(
            status=Status.SKIPPED,
            check_name="sex_chromosome_consistency",
            message="No sex metadata provided. Cannot check.",
        )
    genes = [g.upper() for g in data["genes"]]
    samples = data["samples"]
    m = _get_matrix(data)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    xist_idx = gene_to_idx.get("XIST")
    y_indices = {g: gene_to_idx[g] for g in ("SRY", "RPS4Y1", "DDX3Y", "KDM5D") if g in gene_to_idx}
    if xist_idx is None and not y_indices:
        return Verdict(
            status=Status.SKIPPED,
            check_name="sex_chromosome_consistency",
            message="Neither XIST nor Y-linked genes found in gene list.",
        )
    mismatches = []
    for si, sample in enumerate(samples):
        reported = sex_map.get(sample, "").upper()
        if reported not in ("M", "F"):
            continue
        if xist_idx is not None:
            xist_val = m[si, xist_idx]
            median_expr = float(np.nanmedian(m[si, :]))
            if reported == "M" and xist_val > median_expr * 2:
                mismatches.append((sample, "XIST high in reported male"))
            if reported == "F" and xist_val < median_expr * 0.1:
                mismatches.append((sample, "XIST low in reported female"))
        if y_indices and reported == "F":
            y_vals = [m[si, idx] for idx in y_indices.values()]
            if any(v > 1.0 for v in y_vals):
                mismatches.append((sample, "Y-linked gene expressed in reported female"))
    if mismatches:
        return Verdict(
            status=Status.FAIL,
            check_name="sex_chromosome_consistency",
            message=f"{len(mismatches)} sex/expression mismatch(es): {mismatches[:5]}.",
            details={"mismatches": mismatches},
        )
    return Verdict(
        status=Status.PASS,
        check_name="sex_chromosome_consistency",
        message="Sex metadata consistent with sex-linked gene expression.",
    )


@check(
    name="mitochondrial_fraction",
    failure_mode=(
        "High mitochondrial transcript fraction (>20% in single-cell, "
        ">5% in bulk) signals dead or dying cells or degraded RNA. "
        "AI pipelines that do not filter these cells produce biomarker "
        "signatures driven by cell death, not biology."
    ),
)
def mitochondrial_fraction(
    data: dict[str, Any],
    *,
    threshold: float = 0.20,
    sample_threshold: float = 0.5,
    **kw: Any,
) -> Verdict:
    genes = [g.upper() for g in data["genes"]]
    m = _get_matrix(data)
    mt_indices = [i for i, g in enumerate(genes) if g in MITOCHONDRIAL_GENES]
    if not mt_indices:
        return Verdict(
            status=Status.SKIPPED,
            check_name="mitochondrial_fraction",
            message="No mitochondrial genes found in gene list.",
        )
    sample_totals = np.nansum(m, axis=1)
    mt_totals = np.nansum(m[:, mt_indices], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mt_fracs = np.where(sample_totals > 0, mt_totals / sample_totals, 0.0)
    n_high = int(np.sum(mt_fracs > threshold))
    frac_high = n_high / len(mt_fracs) if len(mt_fracs) > 0 else 0.0
    if frac_high > sample_threshold:
        return Verdict(
            status=Status.FAIL,
            check_name="mitochondrial_fraction",
            message=(
                f"{frac_high:.0%} of samples have MT fraction > {threshold:.0%}. "
                f"This suggests widespread cell death or RNA degradation."
            ),
            details={
                "n_high": n_high,
                "total_samples": len(mt_fracs),
                "median_mt_frac": float(np.median(mt_fracs)),
            },
        )
    if n_high > 0:
        return Verdict(
            status=Status.WARNING,
            check_name="mitochondrial_fraction",
            message=f"{n_high} sample(s) have MT fraction > {threshold:.0%}.",
            details={
                "n_high": n_high,
                "total_samples": len(mt_fracs),
                "median_mt_frac": float(np.median(mt_fracs)),
            },
        )
    return Verdict(
        status=Status.PASS,
        check_name="mitochondrial_fraction",
        message=f"All samples below {threshold:.0%} mitochondrial fraction.",
        details={"median_mt_frac": float(np.median(mt_fracs))},
    )


@check(
    name="duplicate_samples",
    failure_mode=(
        "Technical replicates or copy-pasted rows treated as independent "
        "samples inflate statistical power and produce false discoveries. "
        "AI-generated datasets sometimes contain exact or near-exact "
        "duplicate rows."
    ),
)
def duplicate_samples(
    data: dict[str, Any], *, correlation_threshold: float = 0.999, **kw: Any,
) -> Verdict:
    m = _get_matrix(data)
    n_samples = m.shape[0]
    if n_samples < 2:
        return Verdict(
            status=Status.PASS,
            check_name="duplicate_samples",
            message="Only 1 sample. No duplicates possible.",
        )
    if n_samples > 500:
        return Verdict(
            status=Status.SKIPPED,
            check_name="duplicate_samples",
            message=f"Too many samples ({n_samples}) for pairwise check. Skipped.",
        )
    duplicates = []
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            finite_mask = np.isfinite(m[i]) & np.isfinite(m[j])
            if finite_mask.sum() < 10:
                continue
            r = np.corrcoef(m[i, finite_mask], m[j, finite_mask])[0, 1]
            if r > correlation_threshold:
                si = data["samples"][i] if "samples" in data else str(i)
                sj = data["samples"][j] if "samples" in data else str(j)
                duplicates.append((si, sj, float(r)))
    if duplicates:
        return Verdict(
            status=Status.FAIL,
            check_name="duplicate_samples",
            message=f"{len(duplicates)} near-duplicate sample pair(s) (r > {correlation_threshold}).",
            details={"pairs": duplicates[:10]},
        )
    return Verdict(
        status=Status.PASS,
        check_name="duplicate_samples",
        message="No near-duplicate samples found.",
    )


@check(
    name="feature_sample_ratio",
    failure_mode=(
        "When features vastly outnumber samples (p >> n), any ML model "
        "can find patterns by chance. A 20,000-gene panel on 15 samples "
        "will always produce a 'significant' biomarker — it means nothing."
    ),
)
def feature_sample_ratio(
    data: dict[str, Any], *, max_ratio: float = 100.0, **kw: Any,
) -> Verdict:
    m = _get_matrix(data)
    n_samples, n_features = m.shape
    if n_samples == 0:
        return Verdict(
            status=Status.FAIL,
            check_name="feature_sample_ratio",
            message="Zero samples.",
        )
    ratio = n_features / n_samples
    if ratio > max_ratio:
        return Verdict(
            status=Status.FAIL,
            check_name="feature_sample_ratio",
            message=(
                f"Feature/sample ratio is {ratio:.0f}:1 "
                f"({n_features} features, {n_samples} samples). "
                f"Threshold: {max_ratio:.0f}:1. Overfitting is near-certain."
            ),
            details={"n_features": n_features, "n_samples": n_samples, "ratio": ratio},
        )
    if ratio > 10.0:
        return Verdict(
            status=Status.WARNING,
            check_name="feature_sample_ratio",
            message=(
                f"Feature/sample ratio is {ratio:.0f}:1. "
                f"Regularisation or feature selection is essential."
            ),
            details={"n_features": n_features, "n_samples": n_samples, "ratio": ratio},
        )
    return Verdict(
        status=Status.PASS,
        check_name="feature_sample_ratio",
        message=f"Feature/sample ratio {ratio:.1f}:1.",
        details={"n_features": n_features, "n_samples": n_samples, "ratio": ratio},
    )
