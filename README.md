# custom-inference-engine

## Python environment

Install Python 3.11 and the locked dependencies with uv:

```sh
uv sync
```

Open `model_runner.ipynb` in your editor, select `.venv/bin/python` as the notebook
kernel, and run the cells in order. The first model-loading cell downloads the
pretrained model if it is not already cached.

The notebook handles model loading, tokenization, and saving results. The forward
pass lives in `engine.py`.

## Running tests

```sh
uv run pytest -v
```

Pytest discovers files named `test_*.py` in `tests/` and runs functions named
`test_*`. `PASSED` means the assertions succeeded. A failure shows which
assertion failed and how the outputs differ.

- `tests/test_embeddings.py` checks embedding lookups against the pretrained
  embedding layer, including repeated IDs and vocabulary boundaries.
- `tests/test_rms_norm.py` checks RMSNorm against the pretrained input,
  post-attention, and final normalization layers, including zero and small inputs.
- `tests/conftest.py` supplies shared fixtures: reusable model and input setup
  that pytest passes into tests by matching their argument names. Tests using
  parameterized fixtures run once for each supplied case.

To run just that file:

```sh
uv run pytest tests/test_rms_norm.py -v
```

Importing `engine.py` currently loads the tokenizer and model, so these tests
need the checkpoint downloaded or available in the local Hugging Face cache.
Once cached, run without network access using `HF_HUB_OFFLINE=1 uv run pytest -v`.

Add a `tests/test_<component>.py` file as each new engine operation is implemented.
Keep each comparison focused on that operation, using reference inputs where
possible so a bug in another custom operation does not obscure the result.
