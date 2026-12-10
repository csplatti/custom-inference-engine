import pytest
import torch

from engine import rms_norm


@pytest.fixture(params=["input", "post_attention", "final"])
def reference_norm(reference_model, request):
    if request.param == "input":
        return reference_model.model.layers[0].input_layernorm
    if request.param == "post_attention":
        return reference_model.model.layers[0].post_attention_layernorm
    return reference_model.model.norm


@torch.inference_mode()
def test_rms_norm_matches_pretrained_layer(reference_model, reference_norm, input_ids):
    # Use reference embeddings so this check isolates RMSNorm from our lookup.
    x = reference_model.get_input_embeddings()(input_ids)

    actual = rms_norm(x, reference_norm.weight, reference_model.config.rms_norm_eps)
    expected = reference_norm(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@torch.inference_mode()
def test_rms_norm_handles_zero_and_small_inputs(reference_model, reference_norm):
    # Multiple batches and tokens also exercise normalization along the last axis.
    x = torch.zeros(2, 3, reference_model.config.hidden_size)
    x[0, 1] = 1e-8
    x[1, 2] = torch.linspace(-1, 1, x.shape[-1])
    x = x.to(device=reference_norm.weight.device, dtype=reference_norm.weight.dtype)

    actual = rms_norm(x, reference_norm.weight, reference_model.config.rms_norm_eps)
    expected = reference_norm(x)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
