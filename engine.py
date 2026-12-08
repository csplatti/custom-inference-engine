import torch


@torch.inference_mode()
def forward(model: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Return next-token logits for the first prompt in the batch.

    The caller loads the model in evaluation mode and tokenizes the prompt.
    Replace the model call here when implementing custom inference.
    """

    # inspect model architecture
    print(model.config)
    print(model)

    return model(input_ids, use_cache=False).logits[0, -1].clone()
