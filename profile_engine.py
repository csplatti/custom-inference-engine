from torch.profiler import ProfilerActivity, profile

import engine


def main() -> None:
    prompt = "Explain how a transformer pays attention to earlier tokens."
    ids = engine.tokenizer(prompt, return_tensors="pt").input_ids

    for _ in range(5):
        engine.forward(ids)

    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for _ in range(10):
            engine.forward(ids)

    print(f"Prompt length: {ids.shape[1]} tokens")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))


if __name__ == "__main__":
    main()
