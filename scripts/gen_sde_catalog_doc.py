"""Generate docs/sde_catalog.md from the registry (single source of truth).

Run: ~/.venvs/gliner_onnx/bin/python scripts/gen_sde_catalog_doc.py
"""
from __future__ import annotations

from pathlib import Path

from amex_pii_redactor.catalog import all_sdes

OUT = Path(__file__).resolve().parent.parent / "docs" / "sde_catalog.md"

HEADER = """# SDE Catalog

Generated from `amex_pii_redactor.catalog` — do not edit by hand
(`python scripts/gen_sde_catalog_doc.py` regenerates).

`Detect` marks the v1 free-text detection scope. `Mask` is the token rendered
into redacted output via the mask template (default `<{mask}>`). Where the
source catalog lists a split risk ("P2 / P3") the conservative level is
recorded; SDE_45/SDE_55 record AXP Restricted (the non-Colleague persona).

| SDE | Name | Categories | AXP Class | Risk | Classification | Detect | Mask |
|-----|------|------------|-----------|------|----------------|--------|------|
"""


def main() -> None:
    rows = []
    for s in all_sdes():
        cats = ", ".join(c.value for c in s.categories)
        detect = "yes" if s.detectable else ""
        rows.append(
            f"| {s.sde_id} | {s.name} | {cats} | {s.axp_classification.value} "
            f"| P{int(s.risk)} | {s.sde_classification.value} | {detect} "
            f"| `{s.mask}` |"
        )
    OUT.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
