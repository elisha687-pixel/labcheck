"""Bench-grounded checks.

Each check here is derived from a real, documented failure in a wet-lab
measurement workflow (wetlab-failure-eval). The failure modes are not
hypothetical — ground truth was paid for.

These checks are domain-general: they apply to any AI-generated scientific
result, not just western blots or the original workflow.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from labcheck.core import Status, Verdict, check

NA_TOKENS = {"NA", "N/A", "na", "n/a", "Na", "NaN", "nan", "null", "NULL", "None", "none", "#N/A", "#NA"}


@check(
    name="perfect_metric",
    failure_mode=(
        "AUC = 1.000 on a real biological classification almost certainly "
        "means label leakage: a feature derived from the thing being predicted "
        "is in the model. Cross-validation does not detect leakage because "
        "the leak is present in every fold. "
        "Source: wetlab-failure-eval #04 (auc-one-point-zero)."
    ),
)
def perfect_metric(data: dict[str, Any], *, tolerance: float = 0.001, **kw: Any) -> Verdict:
    metrics = data.get("metrics", {})
    if not metrics:
        return Verdict(
            status=Status.SKIPPED,
            check_name="perfect_metric",
            message="No metrics provided.",
        )
    perfect = []
    for name, value in metrics.items():
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if abs(v - 1.0) < tolerance or abs(v - 0.0) < tolerance:
            perfect.append((name, v))
    if perfect:
        return Verdict(
            status=Status.FAIL,
            check_name="perfect_metric",
            message=(
                f"Suspiciously perfect metric(s): "
                f"{', '.join(f'{n}={v}' for n, v in perfect)}. "
                f"Check for label leakage — is a feature derived from the label?"
            ),
            details={"perfect_metrics": perfect},
        )
    return Verdict(
        status=Status.PASS,
        check_name="perfect_metric",
        message="No suspiciously perfect metrics.",
    )


@check(
    name="prevalence_blind_metric",
    failure_mode=(
        "AUC 0.87 looks good until you learn the positive class is 11% "
        "of the data: precision at that prevalence is 0.14. AUC is "
        "prevalence-independent; precision is not. Reporting AUC alone "
        "on severely imbalanced data conceals unusable performance. "
        "Source: wetlab-failure-eval #05 (auc-versus-precision)."
    ),
)
def prevalence_blind_metric(
    data: dict[str, Any],
    *,
    imbalance_threshold: float = 0.15,
    **kw: Any,
) -> Verdict:
    prevalence = data.get("prevalence")
    metrics = data.get("metrics", {})
    if prevalence is None:
        return Verdict(
            status=Status.SKIPPED,
            check_name="prevalence_blind_metric",
            message="No prevalence provided.",
        )
    has_auc = any(k.lower() in ("auc", "auroc", "roc_auc") for k in metrics)
    has_precision = any(
        k.lower() in ("precision", "ppv", "positive_predictive_value", "f1", "f1_score")
        for k in metrics
    )
    prev = float(prevalence)
    if prev < imbalance_threshold and has_auc and not has_precision:
        return Verdict(
            status=Status.FAIL,
            check_name="prevalence_blind_metric",
            message=(
                f"Prevalence is {prev:.1%} but only AUC is reported, not "
                f"precision or F1. At this prevalence, a good AUC can mask "
                f"unusable precision."
            ),
            details={"prevalence": prev, "metrics_reported": list(metrics.keys())},
        )
    if prev < imbalance_threshold and has_auc:
        return Verdict(
            status=Status.WARNING,
            check_name="prevalence_blind_metric",
            message=(
                f"Prevalence is {prev:.1%}. Both AUC and precision-based "
                f"metrics are present — verify precision is at realistic prevalence."
            ),
            details={"prevalence": prev},
        )
    return Verdict(
        status=Status.PASS,
        check_name="prevalence_blind_metric",
        message="Prevalence and metric selection are consistent.",
    )


@check(
    name="sentinel_collision",
    failure_mode=(
        "A status column containing the literal string 'NA' (meaning "
        "'not usable') is silently coerced to null by the reader, dropping "
        "rows with no error. The status vocabulary collides with the "
        "reader's missing-value convention. "
        "Source: wetlab-failure-eval #09 (na-sentinel-collision)."
    ),
)
def sentinel_collision(data: dict[str, Any], **kw: Any) -> Verdict:
    status_values: list[str] | None = data.get("status_values")
    column_values: dict[str, list[str]] | None = data.get("column_values")
    if status_values is None and column_values is None:
        return Verdict(
            status=Status.SKIPPED,
            check_name="sentinel_collision",
            message="No status values or column values provided.",
        )
    collisions = []
    if status_values is not None:
        for sv in status_values:
            if isinstance(sv, str) and sv.strip() in NA_TOKENS:
                collisions.append(("status", sv))
    if column_values is not None:
        for col_name, values in column_values.items():
            for v in values:
                if isinstance(v, str) and v.strip() in NA_TOKENS:
                    collisions.append((col_name, v))
                    break
    if collisions:
        return Verdict(
            status=Status.FAIL,
            check_name="sentinel_collision",
            message=(
                f"Status token(s) collide with common null conventions: "
                f"{collisions[:10]}. These will be silently dropped by "
                f"pandas, R, or Excel."
            ),
            details={"collisions": collisions},
        )
    return Verdict(
        status=Status.PASS,
        check_name="sentinel_collision",
        message="No sentinel/null collisions found.",
    )


@check(
    name="denominator_provenance",
    failure_mode=(
        "A normalised ratio where numerator and denominator come from "
        "different experimental units (membranes, plates, batches, runs) "
        "is not a within-unit comparison. The resulting values look "
        "plausible and consistent — smoothly wrong, not visibly broken. "
        "Source: wetlab-failure-eval #03 (merged-membranes)."
    ),
)
def denominator_provenance(data: dict[str, Any], **kw: Any) -> Verdict:
    ratios: list[dict[str, str]] | None = data.get("ratios")
    if not ratios:
        return Verdict(
            status=Status.SKIPPED,
            check_name="denominator_provenance",
            message="No ratio provenance provided.",
        )
    crossed = []
    for r in ratios:
        num_unit = r.get("numerator_unit", "")
        den_unit = r.get("denominator_unit", "")
        if num_unit and den_unit and num_unit != den_unit:
            crossed.append(r)
    if crossed:
        return Verdict(
            status=Status.FAIL,
            check_name="denominator_provenance",
            message=(
                f"{len(crossed)} ratio(s) cross experimental-unit boundaries: "
                f"{crossed[:5]}. Numerator and denominator must come from the "
                f"same unit (membrane, plate, batch)."
            ),
            details={"crossed": crossed},
        )
    return Verdict(
        status=Status.PASS,
        check_name="denominator_provenance",
        message="All ratios are within-unit.",
    )


@check(
    name="row_count_conservation",
    failure_mode=(
        "Silent row loss across a pipeline boundary. When 'NA' sentinels "
        "are coerced to null and dropped, or when an exclusion is "
        "destructive rather than flagging, the output has fewer rows than "
        "the input with no error raised. "
        "Source: wetlab-failure-eval #07 (excluded-versus-absent), #09."
    ),
)
def row_count_conservation(data: dict[str, Any], **kw: Any) -> Verdict:
    input_rows = data.get("input_row_count")
    output_rows = data.get("output_row_count")
    expected_exclusions = data.get("expected_exclusions", 0)
    if input_rows is None or output_rows is None:
        return Verdict(
            status=Status.SKIPPED,
            check_name="row_count_conservation",
            message="No row counts provided.",
        )
    expected_output = int(input_rows) - int(expected_exclusions)
    if int(output_rows) != expected_output:
        return Verdict(
            status=Status.FAIL,
            check_name="row_count_conservation",
            message=(
                f"Row count mismatch: input {input_rows}, expected output "
                f"{expected_output} (after {expected_exclusions} exclusions), "
                f"actual output {output_rows}. "
                f"{abs(expected_output - int(output_rows))} row(s) lost or gained silently."
            ),
            details={
                "input": int(input_rows),
                "output": int(output_rows),
                "expected": expected_output,
                "diff": expected_output - int(output_rows),
            },
        )
    return Verdict(
        status=Status.PASS,
        check_name="row_count_conservation",
        message=f"Row counts conserved: {input_rows} → {output_rows}.",
    )


@check(
    name="file_integrity",
    failure_mode=(
        "A script writes a workbook of 177 KB. The file on disk is 243 KB "
        "with a later modification time. Something opened and re-saved it. "
        "Matching numbers do not prove the file is unchanged — formatting, "
        "formulas, stored precision and cached values can all differ. "
        "Source: wetlab-failure-eval #10 (resaved-workbook)."
    ),
)
def file_integrity(data: dict[str, Any], **kw: Any) -> Verdict:
    path = data.get("file_path")
    expected_hash = data.get("expected_hash")
    hash_algo = data.get("hash_algorithm", "sha256")
    if path is None or expected_hash is None:
        return Verdict(
            status=Status.SKIPPED,
            check_name="file_integrity",
            message="No file path or expected hash provided.",
        )
    p = Path(path)
    if not p.exists():
        return Verdict(
            status=Status.ERROR,
            check_name="file_integrity",
            message=f"File not found: {path}",
        )
    h = hashlib.new(hash_algo)
    h.update(p.read_bytes())
    actual = h.hexdigest()
    if actual != expected_hash:
        return Verdict(
            status=Status.FAIL,
            check_name="file_integrity",
            message=(
                f"Hash mismatch for {p.name}. "
                f"Expected: {expected_hash[:16]}... "
                f"Actual: {actual[:16]}... "
                f"File was modified after generation."
            ),
            details={
                "expected": expected_hash,
                "actual": actual,
                "algorithm": hash_algo,
                "file_size": p.stat().st_size,
            },
        )
    return Verdict(
        status=Status.PASS,
        check_name="file_integrity",
        message=f"Hash verified: {p.name}.",
    )


@check(
    name="unsourced_threshold",
    failure_mode=(
        "A script's docstring says 'plan agreed 2026-12-08' and encodes "
        "several thresholds. No instruction from the scientist approving "
        "any of them can be found. Model-chosen parameters are now "
        "documented as agreed, making a model's choice look like a "
        "scientist's decision. "
        "Source: wetlab-failure-eval #11 (claim-of-agreement)."
    ),
)
def unsourced_threshold(data: dict[str, Any], **kw: Any) -> Verdict:
    thresholds: list[dict[str, Any]] | None = data.get("thresholds")
    if not thresholds:
        return Verdict(
            status=Status.SKIPPED,
            check_name="unsourced_threshold",
            message="No thresholds provided.",
        )
    unsourced = []
    for t in thresholds:
        source = t.get("source", "").strip()
        if not source or source.lower() in ("none", "na", "n/a", "unknown", "default"):
            unsourced.append(t)
    if unsourced:
        return Verdict(
            status=Status.FAIL,
            check_name="unsourced_threshold",
            message=(
                f"{len(unsourced)} threshold(s) have no traceable source: "
                f"{[t.get('name', '?') for t in unsourced[:10]]}. "
                f"Model-chosen parameters must not be recorded as agreed."
            ),
            details={"unsourced": unsourced},
        )
    return Verdict(
        status=Status.PASS,
        check_name="unsourced_threshold",
        message=f"All {len(thresholds)} threshold(s) have traceable sources.",
    )


@check(
    name="circular_validation",
    failure_mode=(
        "A measurement is validated against the pipeline's own output on "
        "the same data. If the estimator is systematically displaced, the "
        "check still passes. It tests self-consistency, not correctness. "
        "Source: wetlab-failure-eval #12 (circular-sanity-check)."
    ),
)
def circular_validation(data: dict[str, Any], **kw: Any) -> Verdict:
    validations: list[dict[str, str]] | None = data.get("validations")
    if not validations:
        return Verdict(
            status=Status.SKIPPED,
            check_name="circular_validation",
            message="No validation metadata provided.",
        )
    circular = []
    for v in validations:
        source = v.get("reference_source", "").lower()
        target = v.get("target_source", "").lower()
        if source and target and source == target:
            circular.append(v)
        elif "same" in source or "self" in source or "pipeline" in source:
            circular.append(v)
    if circular:
        return Verdict(
            status=Status.FAIL,
            check_name="circular_validation",
            message=(
                f"{len(circular)} validation(s) are circular — reference and "
                f"target come from the same estimator: {circular[:5]}. "
                f"Self-consistency is not correctness."
            ),
            details={"circular": circular},
        )
    return Verdict(
        status=Status.PASS,
        check_name="circular_validation",
        message="No circular validations detected.",
    )
