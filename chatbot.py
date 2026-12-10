"""Terminal chat interface using the custom inference engine."""

import torch

from engine import MODEL, forward, tokenizer


@torch.inference_mode()
def generate_chat_reply(messages: list[dict[str, str]], max_new_tokens: int = 100) -> str:
    """Generate an assistant reply using the checkpoint's chat template."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    # Tokenize the template directly so role markers and special tokens stay intact.
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=False,
    ).to(MODEL.device)
    prompt_length = ids.shape[1]
    remaining = MODEL.config.max_position_embeddings - prompt_length
    if remaining <= 0:
        raise ValueError("Conversation is full. Use /clear to start a new one.")

    eos_ids = MODEL.config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
    for _ in range(min(max_new_tokens, remaining)):
        logits = forward(ids)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, next_id), dim=1)
        if next_id.item() in eos_ids:
            break
    return tokenizer.decode(ids[0, prompt_length:], skip_special_tokens=True)


def chat(max_new_tokens: int = 100):
    """Run a terminal conversation, retaining history until /clear or exit."""
    if max_new_tokens <= 0:
        raise ValueError("Chat requires max_new_tokens greater than zero")
    print("SmolLM2 terminal chat — /clear resets history; /exit quits.")
    history = []
    try:
        while True:
            message = input("\nYou: ").strip()
            if not message:
                continue
            if message.lower() in ("/exit", "/quit"):
                break
            if message.lower() == "/clear":
                history = []
                print("Conversation cleared.")
                continue

            messages = history + [{"role": "user", "content": message}]
            try:
                response = generate_chat_reply(messages, max_new_tokens=max_new_tokens)
            except ValueError as error:
                print(error)
                continue
            print(f"Assistant: {response}")
            history = messages + [{"role": "assistant", "content": response}]
    except (EOFError, KeyboardInterrupt):
        print()
    print("Goodbye.")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Chat with the custom SmolLM2 engine.")
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Maximum tokens per reply (default: 100)")
    args = parser.parse_args()
    try:
        chat(max_new_tokens=args.max_new_tokens)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
