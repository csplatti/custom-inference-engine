import chatbot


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
    import torch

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
