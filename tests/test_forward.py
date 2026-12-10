import torch

from engine import forward, infer, lm_head


@torch.inference_mode()
def test_lm_head_matches_pretrained_layer(reference_model, input_ids):
    x = reference_model.get_input_embeddings()(input_ids)

    torch.testing.assert_close(lm_head(x), reference_model.lm_head(x), rtol=1e-5, atol=1e-6)


@torch.inference_mode()
def test_custom_forward_matches_reference(reference_model, input_ids):
    expected = reference_model(input_ids, use_cache=False).logits
    actual = forward(input_ids)

    # Small rounding differences accumulate through 30 decoder layers.
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual.argmax(dim=-1), expected.argmax(dim=-1))


@torch.inference_mode()
def test_infer_selects_final_position(reference_model, tokenizer, tmp_path, monkeypatch):
    # Save reference.pt in a temporary directory instead of overwriting the repo's file.
    monkeypatch.chdir(tmp_path)
    prompt = "The capital of France is"
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    expected_scores = reference_model(ids, use_cache=False).logits[0, -1]
    expected_text = tokenizer.decode([expected_scores.argmax().item()])

    assert infer(prompt) == expected_text
    saved = torch.load(tmp_path / "reference.pt", weights_only=True)
    torch.testing.assert_close(saved["input_ids"], ids)
    torch.testing.assert_close(saved["logits"], expected_scores, rtol=1e-4, atol=1e-4)
