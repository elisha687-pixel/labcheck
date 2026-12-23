"""Reference data for gene expression checks.

Housekeeping genes: widely used normalisation references. If these vary
wildly across samples, normalisation failed or batch effects dominate.

Mitochondrial genes: high fraction signals dead/dying cells (single-cell)
or degraded RNA (bulk). The 13 MT-encoded protein-coding genes.

Sex-linked genes: SRY (Y-linked), XIST (X-inactivation). Used to detect
sample swaps when sex metadata is available.
"""

HOUSEKEEPING_GENES: set[str] = {
    "ACTB", "GAPDH", "HPRT1", "RPL13A", "RPLP0", "B2M", "HMBS",
    "SDHA", "TBP", "UBC", "YWHAZ", "PGK1", "PPIA", "GUSB",
    "TFRC", "ALAS1", "EEF1A1", "RPS18", "RPL19", "TUBB",
}

MITOCHONDRIAL_GENES: set[str] = {
    "MT-ND1", "MT-ND2", "MT-ND3", "MT-ND4", "MT-ND4L", "MT-ND5", "MT-ND6",
    "MT-CO1", "MT-CO2", "MT-CO3", "MT-CYB", "MT-ATP6", "MT-ATP8",
    "MT-RNR1", "MT-RNR2",
    "MT-TA", "MT-TC", "MT-TD", "MT-TE", "MT-TF", "MT-TG", "MT-TH",
    "MT-TI", "MT-TK", "MT-TL1", "MT-TL2", "MT-TM", "MT-TN", "MT-TP",
    "MT-TQ", "MT-TR", "MT-TS1", "MT-TS2", "MT-TT", "MT-TV", "MT-TW",
    "MT-TY",
}

SEX_GENES: dict[str, str] = {
    "XIST": "X",
    "SRY": "Y",
    "RPS4Y1": "Y",
    "DDX3Y": "Y",
    "KDM5D": "Y",
    "UTY": "Y",
    "EIF1AY": "Y",
    "ZFY": "Y",
    "TSIX": "X",
}

EXPRESSION_RANGES: dict[str, tuple[float, float]] = {
    "log2_tpm": (-5.0, 25.0),
    "log2_fpkm": (-5.0, 25.0),
    "log2_cpm": (-5.0, 25.0),
    "tpm": (0.0, 1e6),
    "fpkm": (0.0, 1e6),
    "cpm": (0.0, 1e7),
    "counts": (0.0, 1e8),
    "log2_counts": (-1.0, 27.0),
    "logcpm": (-5.0, 25.0),
}
