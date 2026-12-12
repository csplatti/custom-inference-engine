import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

NUM_TYPE = torch.float32
MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct" # "HuggingFaceTB/SmolLM2-135M"
MODEL = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=NUM_TYPE)
MODEL_WEIGHTS = MODEL.state_dict()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


@torch.inference_mode()
def infer(text: str) -> str:
    ids = tokenizer(text, return_tensors="pt").input_ids

    logits = forward(ids)
    # Diagram: select the first prompt's final position, keeping all vocabulary scores.
    scores = logits[0, -1].clone()

    # logs
    # print(ids.tolist(), scores.shape, repr(tokenizer.decode([scores.argmax().item()])))
    torch.save({"input_ids": ids, "logits": scores}, "reference.pt")

    token_id = scores.argmax().item()
    return tokenizer.decode([token_id])


@torch.inference_mode()
def generate(text: str, max_new_tokens: int = 100) -> str:
    """Return a greedy continuation, stopping at EOS, the token limit, or context limit.

    Process the prompt once and reuse its cached keys and values during decoding.
    The returned text excludes the prompt.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")

    ids = tokenizer(text, return_tensors="pt").input_ids.to(MODEL.device)
    prompt_length = ids.shape[1]
    context_limit = MODEL.config.max_position_embeddings
    if prompt_length == 0:
        raise ValueError("The prompt must contain at least one token")
    if prompt_length > context_limit:
        raise ValueError(f"The prompt exceeds the {context_limit}-token context limit")

    return _generate_from_ids(ids, min(max_new_tokens, context_limit - prompt_length))


def _generate_from_ids(ids: torch.Tensor, token_budget: int) -> str:
    """Decode a continuation from prompt IDs within a validated token budget."""
    prompt_length = ids.shape[1]
    eos_ids = MODEL.config.eos_token_id
    if eos_ids is None:
        eos_ids = []
    elif isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    kv_cache = [None] * MODEL.config.num_hidden_layers
    uncached_ids = ids

    for _ in range(token_budget):
        logits = forward(uncached_ids, kv_cache)
        # Select the next token for this single prompt.
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        # Keep IDs intact: do not decode and re-tokenize between steps.
        ids = torch.cat((ids, next_id), dim=1)
        uncached_ids = next_id
        if next_id.item() in eos_ids:
            break

    return tokenizer.decode(ids[0, prompt_length:], skip_special_tokens=True)


def self_attention(x, layer_idx, kv_cache=None):
    """Return concatenated attention heads and update the layer cache if provided."""
    # Input from input_layernorm: [batch, tokens, 576].
    # batches have lists of tokens, each token is an embedding with 576 features

    layer_cache = kv_cache[layer_idx] if kv_cache is not None else None
    past_len = layer_cache[0].shape[-2] if layer_cache is not None else 0

    # 1. Diagram: q_proj / k_proj / v_proj (576 → 576 / 192 / 192).
    prefix = f"model.layers.{layer_idx}.self_attn"

    # Query & Key: product qk (q = Qx, k = Kx) used to compare token similarity
    Q_weight = MODEL_WEIGHTS[f"{prefix}.q_proj.weight"]
    K_weight = MODEL_WEIGHTS[f"{prefix}.k_proj.weight"]
    # Value: value Vx added when tokens are similar
    V_weight = MODEL_WEIGHTS[f"{prefix}.v_proj.weight"]

    # compute q/k/v values for tokens
    q = x @ Q_weight.T
    k = x @ K_weight.T
    v = x @ V_weight.T

    # 2. Diagram: split into heads.
    # Q: 9 heads; K/V: 3 heads; each head has 64 features.
    batch_size, seq_len, _ = x.shape

    num_heads = MODEL.config.num_attention_heads
    num_kv_heads = MODEL.config.num_key_value_heads
    head_dim = MODEL.config.hidden_size // num_heads

    q = q.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)

    # 3. Diagram: RoPE on Q / RoPE on K (separate rotations; shapes unchanged).
    # TODO: understand RoPE
    q = apply_rope(q, start_pos=past_len)
    k = apply_rope(k, start_pos=past_len)
    # V is not rotated.

    if layer_cache is not None:
        past_k, past_v = layer_cache
        k = torch.cat((past_k, k), dim=-2)
        v = torch.cat((past_v, v), dim=-2)

    if kv_cache is not None:
        kv_cache[layer_idx] = (k, v)

    # 4. Diagram: share K/V across query-head groups.
    # Each K/V head is shared by a group of query heads (3 in this model).
    num_groups = num_heads // num_kv_heads
    k = k.repeat_interleave(num_groups, dim=1)
    v = v.repeat_interleave(num_groups, dim=1)

    # TODO: understand causal attention block
    # 5. Diagram: causal attention — softmax(QKᵀ / √d + mask) V.
    # 5a. QKᵀ / √d: scores shaped [batch, heads, query_tokens, key_tokens].
    scores = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
    # 5b. The first query is at position past_len, after the cached tokens.
    future_mask = torch.ones(seq_len, k.shape[-2], device=x.device, dtype=torch.bool)
    future_mask = future_mask.triu(past_len + 1)
    scores = scores.masked_fill(future_mask, float("-inf"))

    # 5c. Softmax over key tokens, then take a weighted sum of their V vectors.
    attention_weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    output = attention_weights @ v

    # TODO: understand step 6
    # 6. Diagram: concatenate attention heads → width 576.
    output = output.transpose(1, 2).reshape(batch_size, seq_len, num_heads * head_dim)
    # The decoder loop applies o_proj and then adds the residual.
    return output


def apply_rope(x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
    """Rotate [batch, heads, tokens, head_dim] using positions starting at start_pos."""
    seq_len, head_dim = x.shape[-2:]
    theta = MODEL.config.rope_parameters["rope_theta"]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(start_pos, start_pos + seq_len, device=x.device, dtype=torch.float32)
    angles = positions[:, None] * inv_freq[None, :]
    angles = torch.cat((angles, angles), dim=-1)
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]

    # Llama pairs the first half of each head with the second half.
    half = head_dim // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin

def mlp(x, layer_idx):
    """Return gated features; the decoder loop applies down_proj and the residual."""
    prefix = f"model.layers.{layer_idx}.mlp"
    gate_weight = MODEL_WEIGHTS[f"{prefix}.gate_proj.weight"]
    up_weight = MODEL_WEIGHTS[f"{prefix}.up_proj.weight"]

    # Diagram: gate_proj and up_proj are parallel branches (576 → 1,536).
    gate = x @ gate_weight.T
    up = x @ up_weight.T

    # Diagram: SiLU on the gate branch, then elementwise multiplication.
    gate = torch.nn.functional.silu(gate)
    hidden = gate * up

    return hidden


def llama_decoder_layer_loop(embeddings, kv_cache):
    x = embeddings
    for layer_idx in range(MODEL.config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"

        # attention
        residual = x
        x = rms_norm(
            x,
            MODEL_WEIGHTS[f"{prefix}.input_layernorm.weight"],
            MODEL.config.rms_norm_eps,
        )
        x = self_attention(x, layer_idx, kv_cache)

        # TODO: understand o_proj
        # 7. Diagram: o_proj (576 → 576), followed by the residual addition.
        x = x @ MODEL_WEIGHTS[f"{prefix}.self_attn.o_proj.weight"].T
        x = residual + x

        # feed-forward branch
        residual = x
        # post-attention layernorm
        x = rms_norm(
            x,
            MODEL_WEIGHTS[f"{prefix}.post_attention_layernorm.weight"],
            MODEL.config.rms_norm_eps,
        )

        # TODO: understand mlp
        # gated feed-forward network (mlp)
        x = mlp(x, layer_idx)

        # TODO: understand down_proj
        # Diagram: down_proj (1,536 → 576), followed by the residual addition.
        x = x @ MODEL_WEIGHTS[f"{prefix}.mlp.down_proj.weight"].T
        x = residual + x
    return x

# inference mode turns off tracking gradients and other stuff
# reduces runtime by eliminating things that are only needed for training
@torch.inference_mode()
def forward(uncached_ids: torch.Tensor, kv_cache=None) -> torch.Tensor: # TODO: Add the type of kv_cache
    """Return vocabulary logits for every position: [batch, tokens, vocabulary].

    Uses the pretrained weights with our custom decoder implementation.
    Expects unpadded input tokens and can use a cache of earlier keys and values.
    """

    # inspect model architecture
    # print(model.config)
    # print(model)

    # tokenize inputs
    # print(input_ids)
    embeddings = embed_tokens(uncached_ids)

    x = llama_decoder_layer_loop(embeddings, kv_cache)

    # Final normalization and vocabulary projection happen after the loop.
    # final rms_norm
    x = rms_norm(x, MODEL_WEIGHTS["model.norm.weight"], MODEL.config.rms_norm_eps)

    # Diagram: lm_head (576 → 49,152 vocabulary logits).
    logits = lm_head(x)
    return logits

# TODO: understand lm_head
def lm_head(x: torch.Tensor) -> torch.Tensor:
    """Project final hidden states into one score per vocabulary token."""
    return x @ MODEL_WEIGHTS["lm_head.weight"].T


@torch.inference_mode()
def embed_tokens(toks: list[int]) -> torch.Tensor:
    """Look up each token ID in the pretrained embedding weight table."""
    weights = MODEL_WEIGHTS["model.embed_tokens.weight"]
    token_ids = torch.as_tensor(toks, dtype=torch.long, device=weights.device)
    return weights[token_ids]


# TODO: understand rms norm, pre-norm vs. post norm
# video: https://www.youtube.com/watch?v=QrYSLXX09j8
@torch.inference_mode()
def rms_norm(x, weight, eps):
    # dim = -1 takes mean of the features
    mean_square = x.square().mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_square + eps) * weight


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate text with the custom SmolLM2 engine.")
    parser.add_argument("prompt", help="Starting text (use chatbot.py for interactive chat)")
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Maximum generated tokens (default: 100)")
    args = parser.parse_args()

    try:
        continuation = generate(args.prompt, max_new_tokens=args.max_new_tokens)
        print(args.prompt + continuation)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
