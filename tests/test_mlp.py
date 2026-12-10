import pytest
import torch

from engine import mlp


@pytest.mark.parametrize("layer_idx", [0, 15, 29])
@torch.inference_mode()
def test_mlp_with_down_projection_matches_pretrained_layer(reference_model, input_ids, layer_idx):
    layer = reference_model.model.layers[layer_idx]
    embeddings = reference_model.get_input_embeddings()(input_ids)
    x = layer.post_attention_layernorm(embeddings)

    actual = mlp(x, layer_idx)
    # down_proj belongs to the decoder loop, outside mlp().
    actual = actual @ layer.mlp.down_proj.weight.T
    expected = layer.mlp(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
