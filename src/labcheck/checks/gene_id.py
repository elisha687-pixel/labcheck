"""Gene identifier validation checks.

Catches AI-invented gene symbols, outdated aliases, and format errors.
"""

from __future__ import annotations

import re
from typing import Any

from labcheck.core import Status, Verdict, check

HGNC_PATTERN = re.compile(r"^[A-Z][A-Z0-9-]*$")
ENSEMBL_PATTERN = re.compile(r"^ENS[A-Z]*G\d{11}(\.\d+)?$")
REFSEQ_PATTERN = re.compile(r"^(NM|NR|XM|XR)_\d+(\.\d+)?$")

DATE_LIKE_GENES = {
    "MARCH1", "MARCH2", "MARCH3", "MARCH4", "MARCH5", "MARCH6",
    "MARCH7", "MARCH8", "MARCH9", "MARCH10", "MARCH11",
    "SEPT1", "SEPT2", "SEPT3", "SEPT4", "SEPT5", "SEPT6",
    "SEPT7", "SEPT8", "SEPT9", "SEPT10", "SEPT11", "SEPT12",
    "DEC1", "DEC2",
}
# HGNC renamed these in 2020: MARCH → MARCHF, SEPT → SEPTIN, DEC → BHLHE
RENAMED_TO = {
    "MARCH": "MARCHF",
    "SEPT": "SEPTIN",
    "DEC1": "BHLHE40",
    "DEC2": "BHLHE41",
}

EXCEL_DATE_PATTERN = re.compile(
    r"^\d{1,2}[/-](Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"|\d{4}[/-]\d{2}[/-]\d{2}$",
    re.IGNORECASE,
)


@check(
    name="gene_symbol_format",
    failure_mode=(
        "AI models invent gene names that look plausible but do not exist. "
        "A gene list containing 'BRAF2', 'TP54', or 'FOXJ3L' wastes every "
        "downstream analysis. This check catches format violations, not "
        "existence — it is fast but not sufficient alone."
    ),
)
def gene_symbol_format(data: dict[str, Any], **kw: Any) -> Verdict:
    genes = data.get("genes", [])
    if not genes:
        return Verdict(
            status=Status.ERROR,
            check_name="gene_symbol_format",
            message="No gene list provided.",
        )
    bad = []
    for g in genes:
        g_upper = g.strip().upper()
        if not g_upper:
            bad.append(g)
        elif not (HGNC_PATTERN.match(g_upper) or ENSEMBL_PATTERN.match(g) or REFSEQ_PATTERN.match(g)):
            bad.append(g)
    if bad:
        return Verdict(
            status=Status.FAIL,
            check_name="gene_symbol_format",
            message=f"{len(bad)} gene identifier(s) have invalid format: {bad[:10]}.",
            details={"invalid": bad[:50], "total_invalid": len(bad)},
        )
    return Verdict(
        status=Status.PASS,
        check_name="gene_symbol_format",
        message=f"All {len(genes)} gene identifiers have valid format.",
    )


@check(
    name="excel_date_corruption",
    failure_mode=(
        "Excel silently converts gene symbols to dates: MARCH1 → 1-Mar, "
        "SEPT2 → 2-Sep. This has corrupted 30%+ of published supplementary "
        "gene lists (Ziemann et al. 2016, confirmed still occurring 2023). "
        "AI models trained on these lists propagate the corruption."
    ),
)
def excel_date_corruption(data: dict[str, Any], **kw: Any) -> Verdict:
    genes = data.get("genes", [])
    corrupted = []
    for g in genes:
        if EXCEL_DATE_PATTERN.match(g.strip()):
            corrupted.append(g)
    renamed_old = []
    for g in genes:
        g_upper = g.strip().upper()
        if g_upper in DATE_LIKE_GENES:
            prefix = g_upper.rstrip("0123456789")
            if prefix in RENAMED_TO:
                renamed_old.append((g, f"{RENAMED_TO[prefix]}{g_upper[len(prefix):]}"))
    if corrupted:
        return Verdict(
            status=Status.FAIL,
            check_name="excel_date_corruption",
            message=(
                f"{len(corrupted)} gene(s) look like Excel-converted dates: "
                f"{corrupted[:10]}."
            ),
            details={"corrupted": corrupted},
        )
    if renamed_old:
        return Verdict(
            status=Status.WARNING,
            check_name="excel_date_corruption",
            message=(
                f"{len(renamed_old)} gene(s) use pre-2020 symbols vulnerable to "
                f"Excel corruption: {[(old, new) for old, new in renamed_old[:5]]}. "
                f"HGNC renamed these; consider updating."
            ),
            details={"old_symbols": renamed_old},
        )
    return Verdict(
        status=Status.PASS,
        check_name="excel_date_corruption",
        message="No Excel date corruption detected.",
    )


@check(
    name="duplicate_genes",
    failure_mode=(
        "Duplicate gene symbols in a feature list cause silent double-counting "
        "in enrichment analysis and corrupt variance estimates. AI-generated "
        "gene lists sometimes repeat entries."
    ),
)
def duplicate_genes(data: dict[str, Any], **kw: Any) -> Verdict:
    genes = data.get("genes", [])
    seen: dict[str, int] = {}
    for g in genes:
        key = g.strip().upper()
        seen[key] = seen.get(key, 0) + 1
    dups = {g: cnt for g, cnt in seen.items() if cnt > 1}
    if dups:
        return Verdict(
            status=Status.FAIL,
            check_name="duplicate_genes",
            message=f"{len(dups)} duplicated gene symbol(s): {list(dups.items())[:10]}.",
            details={"duplicates": dups},
        )
    return Verdict(
        status=Status.PASS,
        check_name="duplicate_genes",
        message=f"All {len(genes)} gene symbols are unique.",
    )
