import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(name)
num_type=torch.float32
model = AutoModelForCausalLM.from_pretrained(name, dtype=num_type)

@torch.inference_mode()
def infer(text: str) -> str:
    ids = tokenizer(text, return_tensors="pt").input_ids

    scores = forward(ids)

    # logs
    # print(ids.tolist(), scores.shape, repr(tokenizer.decode([scores.argmax().item()])))
    torch.save({"input_ids": ids, "logits": scores}, "reference.pt")

    # TODO: implement real inference. Model calls built in engine
    token_id = scores.argmax().item()
    return tokenizer.decode([token_id])

# inference mode turns off tracking gradients and other stuff
# reduces runtime by eliminating things that are only needed for training
@torch.inference_mode()
def forward(input_ids: torch.Tensor) -> torch.Tensor:
    """Return next-token logits for the first prompt in the batch.

    The caller loads the model in evaluation mode and tokenizes the prompt.
    Replace the model call here when implementing custom inference.
    """

    # inspect model architecture
    # print(model.config)
    # print(model)

    # tokenize inputs
    # print(input_ids)


    return model(input_ids, use_cache=False).logits[0, -1].clone()

@torch.inference_mode()
def embed_tokens(toks: list[int]) -> torch.Tensor:
    """Look up each token ID in the pretrained embedding weight table."""
    weights = model.state_dict()["model.embed_tokens.weight"]
    token_ids = torch.as_tensor(toks, dtype=torch.long, device=weights.device)
    return weights[token_ids]

# TODO: understand rms norm, pre-norm vs. post norm
# video: https://www.youtube.com/watch?v=QrYSLXX09j8
@torch.inference_mode()
def rms_norm(x, weight, eps):
    # dim = -1 takes mean of the features
    mean_square = x.square().mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_square + eps) * weight
