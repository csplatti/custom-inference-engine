import torch

import chatbot
import engine


def test_chat_keeps_history_and_clears_it(monkeypatch, capsys):
    messages = iter(["Hello", "Tell me more", "/clear", "New topic", "/exit"])
    prompts = []
    monkeypatch.setattr("builtins.input", lambda _: next(messages))

    def fake_generate(messages, max_new_tokens):
        prompts.append(messages)
        assert max_new_tokens == 5
        return "Hi!"

    monkeypatch.setattr(chatbot, "generate_chat_reply", fake_generate)
    chatbot.chat(max_new_tokens=5)

    assert prompts[0] == [{"role": "user", "content": "Hello"}]
    assert prompts[1] == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "Tell me more"},
    ]
    assert prompts[2] == [{"role": "user", "content": "New topic"}]
    output = capsys.readouterr().out
    assert "invented turn" not in output
    assert "Conversation cleared." in output
    assert "Goodbye." in output


def test_chat_handles_end_of_input(monkeypatch, capsys):
    def end_of_input(_):
        raise EOFError

    monkeypatch.setattr("builtins.input", end_of_input)
    chatbot.chat()
    assert "Goodbye." in capsys.readouterr().out


def test_chat_template_generation_matches_reference(reference_model, tokenizer):
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "What is 2 + 2?"},
    ]
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=False,
    ).to(reference_model.device)
    prompt_length = ids.shape[1]
    eos_ids = reference_model.config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
    with torch.inference_mode():
        for _ in range(6):
            next_id = reference_model(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat((ids, next_id), dim=1)
            if next_id.item() in eos_ids:
                break
    expected = tokenizer.decode(ids[0, prompt_length:], skip_special_tokens=True)
    assert chatbot.generate_chat_reply(messages, max_new_tokens=6) == expected


def test_chat_reuses_cache_for_decode(monkeypatch, tokenizer):
    token_id = tokenizer("Hello", add_special_tokens=False).input_ids[0]
    eos_id = engine.MODEL.config.eos_token_id
    eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    assert eos_id is not None
    calls = []

    def fake_forward(ids, kv_cache):
        if not calls:
            assert all(layer_cache is None for layer_cache in kv_cache)
        calls.append((ids.clone(), kv_cache))
        logits = torch.zeros((1, ids.shape[1], engine.MODEL.config.vocab_size), device=ids.device)
        logits[0, -1, token_id if len(calls) == 1 else eos_id] = 1
        return logits

    monkeypatch.setattr(engine, "forward", fake_forward)
    reply = chatbot.generate_chat_reply([{"role": "user", "content": "Hi"}], max_new_tokens=3)

    assert len(calls) == 2
    assert calls[0][0].shape[1] > 1
    assert calls[1][0].tolist() == [[token_id]]
    assert calls[1][1] is calls[0][1]
    assert reply == tokenizer.decode([token_id], skip_special_tokens=True)
