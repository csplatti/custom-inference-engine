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

## Generate text in the terminal

Start interactive chat:

```sh
uv run chatbot.py
```

Enter a message at `You:` and wait for the response. Conversation history is kept
in memory. Use `/clear` to reset it, or `/exit`, Ctrl+C, or Ctrl+D to quit.
Set `--max-new-tokens 50` to change the per-response limit. Terminal chat uses
the selected checkpoint's chat template, with user/assistant roles and its
special tokens. The selected checkpoint is SmolLM2-135M-Instruct.
`from chatbot import generate_chat_reply` also exposes this mode to notebooks.
The chat interface and chat-template handling live in `chatbot.py`. Plain-text
`generate()` and single-token `infer()` retain their existing behavior.

For a single prompt:

```sh
uv run engine.py "The capital of France is" --max-new-tokens 50
```

This prints the prompt followed by its generated continuation. Generation uses
greedy decoding and stops at EOS, the token limit (100 by default), or the context
limit. The first run downloads the model if it is not already cached.
Use `uv run engine.py --help` to see the command options.

## Benchmark performance

Run the benchmark before and after a change on the same machine:

```sh
uv run benchmark_engine.py
```

It uses two warmups and five timed runs per workload. The two `forward()` cases
use fixed token IDs with input lengths of 32 and 256. The generation case times
`generate()` on a fixed prompt with a limit of 16 new tokens, including
tokenization and text decoding. Generation may end early, so that result is
request latency in milliseconds.

Each run appends its timing samples, medians, Git commit, working tree status,
and environment settings to the local, ignored `benchmark_results.jsonl` file.
The script compares medians with the latest run that has matching settings. A
negative percentage means the current run was faster. If the generated text
changes, the script flags it and skips that workload's percentage comparison.

View the saved runs without loading the model:

```sh
uv run benchmark_engine.py --history
```

Run on an otherwise idle machine for more consistent timings. Use
`profile_engine.py` when you want to see which PyTorch operations account for
the time. Increment `WORKLOAD_VERSION` if you change the benchmark inputs or
what the timer includes.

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
