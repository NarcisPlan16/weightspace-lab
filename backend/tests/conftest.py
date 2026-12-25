import pytest

from weightspace import i18n


@pytest.fixture(autouse=True)
def catalan(monkeypatch):
    """Most tests read the messages in Catalan; `test_i18n.py` covers English and the choice of language."""
    monkeypatch.setattr(i18n, "DEFAULT", "ca")
