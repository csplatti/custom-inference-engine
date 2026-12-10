import pytest
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from engine import apply_rope, self_attention


@pytest.mark.parametrize("layer_idx", [0, 29])
@torch.inference_mode()
def test_rope_matches_reference(reference_model, input_ids, layer_idx):
    layer = reference_model.model.layers[layer_idx]
    x = layer.input_layernorm(reference_model.get_input_embeddings()(input_ids))
    batch, tokens, _ = x.shape
    config = reference_model.config
    head_dim = config.hidden_size // config.num_attention_heads

    # The reference projects Q/K/V and applies its own rotary implementation.
    q = layer.self_attn.q_proj(x).reshape(
        batch, tokens, config.num_attention_heads, head_dim
    ).transpose(1, 2)
    k = layer.self_attn.k_proj(x).reshape(
        batch, tokens, config.num_key_value_heads, head_dim
    ).transpose(1, 2)
    position_ids = torch.arange(tokens, device=x.device).unsqueeze(0).expand(batch, -1)
    cos, sin = reference_model.model.rotary_emb(x, position_ids)
    expected_q, expected_k = apply_rotary_pos_emb(q, k, cos, sin)

    actual_q = apply_rope(q)
    actual_k = apply_rope(k)

    torch.testing.assert_close(actual_q, expected_q, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_k, expected_k, rtol=1e-5, atol=1e-6)
    # Position zero has zero rotation angle, so its Q/K must be unchanged.
    torch.testing.assert_close(actual_q[:, :, 0], q[:, :, 0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_k[:, :, 0], k[:, :, 0], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("layer_idx", [0, 29])
@torch.inference_mode()
def test_self_attention_with_output_projection_matches_reference(reference_model, input_ids, layer_idx):
    layer = reference_model.model.layers[layer_idx]
    x = layer.input_layernorm(reference_model.get_input_embeddings()(input_ids))
    batch, tokens, _ = x.shape
    positions = torch.arange(tokens, device=x.device).unsqueeze(0).expand(batch, -1)
    position_embeddings = reference_model.model.rotary_emb(x, positions)
    mask = torch.full((tokens, tokens), float("-inf"), device=x.device, dtype=x.dtype).triu(1)

    expected, _ = layer.self_attn(
        x, position_embeddings=position_embeddings, attention_mask=mask[None, None]
    )
    actual = self_attention(x, layer_idx)
    # o_proj now belongs to the decoder loop, outside self_attention().
    actual = actual @ layer.self_attn.o_proj.weight.T

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def test_future_tokens_cannot_change_earlier_outputs(reference_model):
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 5, reference_model.config.hidden_size, generator=generator)
    x = x.to(reference_model.get_input_embeddings().weight)
    changed = x.clone()
    changed[:, -1] += 10

    original_output = self_attention(x, 0)
    changed_output = self_attention(changed, 0)

    torch.testing.assert_close(original_output[:, :-1], changed_output[:, :-1], rtol=0, atol=0)
    assert not torch.allclose(original_output[:, -1], changed_output[:, -1])
