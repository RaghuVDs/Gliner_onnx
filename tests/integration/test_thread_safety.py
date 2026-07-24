"""A shared Redactor must be safe and deterministic across threads."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from amex_pii_redactor import RedactorConfig
from amex_pii_redactor.engine import Redactor

DOCS = [
    "ssn 123-45-6789 on record",
    "email jane_doe4@corpmail.io thanks",
    "call (555) 867-5309 now",
    "card 3782 822463 10005 charged",
    "from ip 10.20.30.40 today",
]


def test_shared_redactor_across_threads_pattern_only():
    with Redactor(RedactorConfig(enable_ml=False)) as r:
        expected = [r.redact(d).redacted_text for d in DOCS]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in range(20):  # 20 rounds x 5 docs across 8 threads
                results = list(pool.map(lambda d: r.redact(d).redacted_text, DOCS))
                assert results == expected


@pytest.mark.model
def test_shared_redactor_across_threads_with_ml(model_dir):
    with Redactor(RedactorConfig(model_dir=str(model_dir))) as r:
        expected = [r.redact(d).redacted_text for d in DOCS]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda d: r.redact(d).redacted_text, DOCS * 4))
            assert results == expected * 4
