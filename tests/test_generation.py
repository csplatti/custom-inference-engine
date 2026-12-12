import pytest
import torch

import engine


@pytest.mark.parametrize("prompt", ["The capital of France is", "I am a big fan of the"])
@torch.inference_mode()
def test_generation_matches_reference(reference_model, tokenizer, prompt):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(reference_model.device)
    prompt_length = ids.shape[1]
    eos_ids = reference_model.config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
    for _ in range(6):
        logits = reference_model(ids, use_cache=False).logits
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, next_id), dim=1)
        if next_id.item() in eos_ids:
            break
    expected = tokenizer.decode(ids[0, prompt_length:], skip_special_tokens=True)

    assert engine.generate(prompt, max_new_tokens=6) == expected


def test_generation_stops_at_eos(monkeypatch, tokenizer):
    calls = []
    token_id = tokenizer("Hello", add_special_tokens=False).input_ids[0]
    eos_id = engine.MODEL.config.eos_token_id
    eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    assert eos_id is not None

    def fake_forward(ids, kv_cache=None):
        calls.append(ids.clone())
        logits = torch.full((1, ids.shape[1], engine.MODEL.config.vocab_size), -100.0)
        logits[0, -1, token_id if len(calls) == 1 else eos_id] = 100.0
        return logits.to(ids.device)

    monkeypatch.setattr(engine, "forward", fake_forward)
    result = engine.generate("A prompt", max_new_tokens=10)

    assert len(calls) == 2
    assert calls[1].tolist() == [[token_id]]
    assert result == tokenizer.decode([token_id], skip_special_tokens=True)


def test_zero_limit_does_not_run_forward(monkeypatch):
    def unexpected_forward(ids):
        pytest.fail("A zero token limit must not run a forward pass")

    monkeypatch.setattr(engine, "forward", unexpected_forward)
    assert engine.generate("Hello", max_new_tokens=0) == ""


def test_generation_rejects_negative_limit():
    with pytest.raises(ValueError, match="non-negative"):
        engine.generate("Hello", max_new_tokens=-1)


def test_generation_rejects_empty_prompt():
    with pytest.raises(ValueError, match="at least one token"):
        engine.generate("")


def test_generation_respects_context_limit(monkeypatch, tokenizer):
    prompt = "The capital of France is"
    prompt_length = len(tokenizer(prompt).input_ids)
    monkeypatch.setattr(engine.MODEL.config, "max_position_embeddings", prompt_length)
    assert engine.generate(prompt) == ""
    monkeypatch.setattr(engine.MODEL.config, "max_position_embeddings", prompt_length - 1)
    with pytest.raises(ValueError, match="context limit"):
        engine.generate(prompt)
