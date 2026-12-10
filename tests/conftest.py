"""Shared test inputs; pytest makes these fixtures available to every test file."""

import pytest


@pytest.fixture(scope="session")
def reference_model():
    # engine loads the checkpoint once; reuse it throughout the test session.
    from engine import MODEL

    return MODEL


@pytest.fixture(scope="session")
def tokenizer():
    from engine import tokenizer

    return tokenizer


@pytest.fixture(
    params=["The capital of France is", "Hello"], ids=["five-tokens", "short-prompt"]
)
def input_ids(tokenizer, request):
    return tokenizer(request.param, return_tensors="pt").input_ids
