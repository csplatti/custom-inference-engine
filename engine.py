import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(name)
num_type=torch.float32
model = AutoModelForCausalLM.from_pretrained(name, dtype=num_type)

# inference mode turns off tracking gradients and other stuff
# reduces runtime by eliminating things that are only needed for training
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

@torch.inference_mode()
def embed_tokens(toks: list[int]) -> torch.Tensor:
    """Look up each token ID in the pretrained embedding weight table."""
    weights = model.state_dict()["model.embed_tokens.weight"]
    token_ids = torch.as_tensor(toks, dtype=torch.long, device=weights.device)
    return weights[token_ids]
