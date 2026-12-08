# SmolLM2-135M architecture

LlamaForCausalLM · 30 decoder layers · hidden width 576 · vocabulary size 49,152.

## Full model

```mermaid
flowchart TD
    IDs["Input token IDs<br/>[B, T]"]
    Embed["Token embedding<br/>49,152 × 576"]
    Layers["30 decoder layers<br/>Layers 0–29; each has its own weights<br/>[B, T, 576]"]
    Norm["Final RMSNorm<br/>576 features; epsilon = 1e-5"]
    Head["Language-model head<br/>Linear: 576 → 49,152; no bias"]
    Logits["Vocabulary logits<br/>[B, T, 49,152]"]
    Select["Your engine: logits[0, -1]<br/>49,152 next-token scores"]
    Decode["argmax → token ID → tokenizer.decode<br/>One predicted next token"]
    IDs --> Embed --> Layers --> Norm --> Head --> Logits --> Select --> Decode
```

`B` is batch size; `T` is sequence length. Logits are scores before softmax.

## Inside one decoder layer

```mermaid
flowchart TD
    X["Input x<br/>[B, T, 576]"]
    Norm1["input_layernorm<br/>RMSNorm; epsilon = 1e-5"]

    subgraph Attention["Self-attention"]
        Q["q_proj<br/>576 → 576"]
        K["k_proj<br/>576 → 192"]
        V["v_proj<br/>576 → 192"]
        RQ["Split into heads<br/>Apply RoPE to Q"]
        RK["Split into heads<br/>Apply RoPE to K"]
        RV["Split into heads"]
        Attn["Causal attention<br/>softmax(Q Kᵀ / √d + causal mask) V<br/>K/V heads shared across query-head groups"]
        Concat["Concatenate query-head outputs<br/>Width 576"]
        O["o_proj<br/>576 → 576"]
        Q --> RQ --> Attn
        K --> RK --> Attn
        V --> RV --> Attn
        Attn --> Concat --> O
    end

    Add1((+))
    Norm2["post_attention_layernorm<br/>RMSNorm; epsilon = 1e-5"]

    subgraph MLP["Gated feed-forward network"]
        Gate["gate_proj<br/>576 → 1,536"]
        Up["up_proj<br/>576 → 1,536"]
        SiLU["SiLU activation"]
        Product["Elementwise multiplication<br/>Width 1,536"]
        Down["down_proj<br/>1,536 → 576"]
        Gate --> SiLU --> Product
        Up --> Product
        Product --> Down
    end

    Add2((+))
    Output["Output<br/>[B, T, 576]<br/>To next decoder layer or final RMSNorm"]

    X --> Norm1
    Norm1 --> Q
    Norm1 --> K
    Norm1 --> V
    O --> Add1
    X -->|residual| Add1
    Add1 --> Norm2
    Norm2 --> Gate
    Norm2 --> Up
    Down --> Add2
    Add1 -->|residual| Add2
    Add2 --> Output
```

All linear projections shown above have no bias. `d` is the per-head query/key
dimension. The causal mask prevents a token from attending to later positions.
RoPE supplies position information to Q and K inside attention; token embeddings
are a separate lookup of pretrained vectors.

## SVG version

If your Markdown viewer does not render Mermaid, the original diagram is embedded below:

![SmolLM2-135M architecture diagram](model_architecture.svg)
