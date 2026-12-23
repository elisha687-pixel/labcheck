"""Tests for gene identifier checks."""

from labcheck.checks.gene_id import (
    duplicate_genes,
    excel_date_corruption,
    gene_symbol_format,
)
from labcheck.core import Status


# --- gene_symbol_format ---

class TestGeneSymbolFormat:
    def test_pass_hgnc(self):
        v = gene_symbol_format({"genes": ["BRAF", "TP53", "EGFR", "MYC"]})
        assert v.status == Status.PASS

    def test_pass_ensembl(self):
        v = gene_symbol_format({"genes": ["ENSG00000157764", "ENSG00000141510"]})
        assert v.status == Status.PASS

    def test_fail_bad_format(self):
        v = gene_symbol_format({"genes": ["BRAF", "123bad", "tp53 extra", ""]})
        assert v.status == Status.FAIL
        assert v.details["total_invalid"] == 3

    def test_error_no_genes(self):
        v = gene_symbol_format({"genes": []})
        assert v.status == Status.ERROR


# --- excel_date_corruption ---

class TestExcelDateCorruption:
    def test_pass(self):
        v = excel_date_corruption({"genes": ["BRAF", "TP53", "MARCHF1"]})
        assert v.status == Status.PASS

    def test_fail_date_format(self):
        v = excel_date_corruption({"genes": ["1-Mar", "2-Sep", "BRAF"]})
        assert v.status == Status.FAIL
        assert len(v.details["corrupted"]) == 2

    def test_warning_old_symbol(self):
        v = excel_date_corruption({"genes": ["MARCH1", "SEPT2", "BRAF"]})
        assert v.status == Status.WARNING


# --- duplicate_genes ---

class TestDuplicateGenes:
    def test_pass(self):
        v = duplicate_genes({"genes": ["BRAF", "TP53", "EGFR"]})
        assert v.status == Status.PASS

    def test_fail(self):
        v = duplicate_genes({"genes": ["BRAF", "TP53", "BRAF", "EGFR", "TP53"]})
        assert v.status == Status.FAIL
        assert "BRAF" in v.details["duplicates"]
