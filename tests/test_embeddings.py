import torch

from engine import embed_tokens


@torch.inference_mode()
def test_embeddings_match_pretrained_layer(reference_model, input_ids):
    actual = embed_tokens(input_ids)
    expected = reference_model.get_input_embeddings()(input_ids)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_embeddings_accept_list_with_repeated_and_boundary_ids(reference_model):
    token_ids = [0, reference_model.config.vocab_size - 1, 0]

    actual = embed_tokens(token_ids)
    embedding = reference_model.get_input_embeddings()
    expected = embedding(torch.tensor(token_ids, device=embedding.weight.device))

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
