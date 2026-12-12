# Performance log

Add an entry for each optimization. Record the commits, model, device, workload,
raw timings, and correctness check so the comparison can be repeated. For
routine snapshots, use [benchmark_engine.py](benchmark_engine.py).

## KV cache

On December 12, 2026, the KV cache cut median request time from **4.71 s to
0.57 s** for a 512-token prompt followed by 16 generated tokens. The speedup
grew from **3.50×** at 32 input tokens to **8.26×** at 512.

| Prompt tokens | Before (ms) | With KV cache (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 32 | 906.433 | 259.284 | 3.50× |
| 128 | 1,877.657 | 375.761 | 5.00× |
| 256 | 2,761.004 | 464.828 | 5.94× |
| 512 | 4,710.872 | 570.624 | 8.26× |

The old generation loop ran a full forward pass over the growing prefix at
every step. The KV cache version processes the prompt once, then passes just
the newest token through the decoder and reuses the previous keys and values.
These timings apply to `engine.generate()`. At the time of the benchmark,
the terminal chatbot still used its own uncached generation loop.

### How this was measured

- Loaded `engine.py` directly from commits `2cea4fa` and `555803b` in the same
  Python process. Both versions shared the same SmolLM2-135M-Instruct model
  and tokenizer. This ran on an arm64 Mac with macOS 26.6.2, FP32 weights, 12
  PyTorch CPU threads, Python 3.11.0, PyTorch 2.15.0, and Transformers 5.26.0.
- Built four prompts by taking 32, 128, 256, and 512 tokens from the same
  passage. Disabled EOS stopping in memory so both versions ran exactly 16
  generation steps. The generated token IDs matched for all four prompts
  during warmup.
- Ran two warmups and five timed requests per version per prompt. Alternated
  which version ran first in each pair. Timed the full `generate()` call,
  including tokenization, prefill, decode, and detokenization. Model loading
  and warmup happened before timing.
- Took the median of each set of five samples and divided the before median
  by the cached median. This fixed-workload comparison uses its own prompt
  and EOS settings. The routine benchmark's generation case can stop early.

<details>
<summary>Individual timings in milliseconds</summary>

Samples appear in measurement order, rounded to three decimals.

| Prompt tokens | Before | With KV cache |
| ---: | --- | --- |
| 32 | 899.298, 906.433, 925.503, 884.569, 914.820 | 259.841, 259.284, 256.035, 243.139, 277.090 |
| 128 | 1856.557, 1879.452, 1885.854, 1871.151, 1877.657 | 372.660, 375.761, 364.618, 376.233, 379.393 |
| 256 | 2764.045, 2797.688, 2747.372, 2674.826, 2761.004 | 460.052, 459.646, 505.794, 482.601, 464.828 |
| 512 | 4736.905, 4649.405, 4710.872, 4676.314, 4737.046 | 585.346, 557.188, 559.407, 576.404, 570.624 |

</details>

### Reproduce the comparison

Run from the repo root after `uv sync --frozen`. Both commits must be present
in the clone. The command pins the model revision found in the local cache
after the original run. Remove `HF_HUB_OFFLINE=1` if the checkpoint needs to
be downloaded. The output includes all five samples, both medians in
milliseconds, and their ratio.

<details>
<summary>Copyable benchmark command</summary>

```sh
HF_HUB_OFFLINE=1 uv run --frozen python - <<'PY'
import subprocess
from statistics import median
from time import perf_counter
from types import ModuleType
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REVISIONS = (
    "2cea4fa1a100a47a1db0060730425df3ea1f3cb0",
    "555803b7ffff11459c0a78a135571be6755a5b29",
)
CHECKPOINT = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PROMPT_LENGTHS = (32, 128, 256, 512)
NEW_TOKENS = 16
PASSAGE = (
    "The village stood beside a quiet river. Every morning, the people crossed the "
    "old stone bridge on their way to the market. They traded fresh bread, flowers, "
    "and stories about the weather. One day a traveler arrived and asked about the "
    "path through the mountains. A baker pointed toward the forest and offered a map. "
) * 20


def load_engine(revision):
    path = f"{revision}:engine.py"
    source = subprocess.check_output(["git", "show", path])
    module = ModuleType(f"engine_{revision}")
    exec(compile(source, path, "exec"), vars(module))
    assert module.MODEL_NAME == CHECKPOINT
    return module


torch.set_num_threads(12)
model = AutoModelForCausalLM.from_pretrained(
    CHECKPOINT, revision=MODEL_REVISION, dtype=torch.float32
)
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=MODEL_REVISION)
assert model.device.type == "cpu"

with (
    patch.object(AutoModelForCausalLM, "from_pretrained", return_value=model),
    patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer),
):
    before, after = (load_engine(revision) for revision in REVISIONS)

versions = (before, after)
source_ids = tokenizer(PASSAGE, add_special_tokens=False).input_ids

with patch.object(model.config, "eos_token_id", None):
    for case, length in enumerate(PROMPT_LENGTHS):
        prompt = tokenizer.decode(source_ids[:length], clean_up_tokenization_spaces=False)
        assert tokenizer(prompt, return_tensors="pt").input_ids.shape == (1, length)

        expected_texts, expected_ids = [], []
        for version in versions:
            with patch.object(tokenizer, "decode", wraps=tokenizer.decode) as decode:
                text = version.generate(prompt, max_new_tokens=NEW_TOKENS)
                token_ids = decode.call_args.args[0].tolist()
            assert len(token_ids) == NEW_TOKENS
            assert version.generate(prompt, max_new_tokens=NEW_TOKENS) == text
            expected_ids.append(token_ids)
            expected_texts.append(text)
        assert expected_ids[0] == expected_ids[1]

        samples = [[], []]
        for run in range(5):
            order = (0, 1) if (run + case) % 2 == 0 else (1, 0)
            for index in order:
                start = perf_counter()
                text = versions[index].generate(prompt, max_new_tokens=NEW_TOKENS)
                samples[index].append((perf_counter() - start) * 1000)
                assert text == expected_texts[index]

        before_ms, after_ms = map(median, samples)
        print(f"{length} prompt tokens | {before_ms:.3f} ms -> {after_ms:.3f} ms"
              f" | {before_ms / after_ms:.2f}x", flush=True)
        print("  samples (ms)", [[round(ms, 3) for ms in group] for group in samples],
              flush=True)
PY
```

</details>
