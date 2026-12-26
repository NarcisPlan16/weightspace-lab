import os

# One PyTorch thread: the networks are tiny and sharing them out costs more than it saves. Must come before importing torch.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest  # noqa: E402

from weightspace import i18n  # noqa: E402


@pytest.fixture(autouse=True)
def catalan(monkeypatch):
    """Most tests read the messages in Catalan; `test_i18n.py` covers English and the choice of language."""
    monkeypatch.setattr(i18n, "DEFAULT", "ca")
