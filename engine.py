import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
ids = tokenizer("The capital of France is", return_tensors="pt").input_ids

with torch.inference_mode():
    scores = model(ids, use_cache=False).logits[0, -1].clone()

print(ids.tolist(), scores.shape, repr(tokenizer.decode([scores.argmax().item()])))
torch.save({"input_ids": ids, "logits": scores}, "reference.pt")