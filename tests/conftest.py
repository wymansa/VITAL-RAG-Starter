"""Shared fixtures for the generation evaluation suite."""
import json
from pathlib import Path

import pytest

GOLDEN = json.loads((Path(__file__).parent / "golden.json").read_text(encoding="utf-8"))


def pytest_configure(config):
    config.addinivalue_line("markers", "llm: calls the language model (slow, run nightly)")


def _ollama_available():
    try:
        from ollama import list as ollama_list

        ollama_list()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def ask():
    """The function under test: ask(question, context) -> answer."""
    if not _ollama_available():
        pytest.skip("Ollama is not running; start it with: ollama serve")
    from llm import ask_llm

    return ask_llm
