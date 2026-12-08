# custom-inference-engine

## Python environment

Install Python 3.11 and the locked dependencies with uv:

```sh
uv sync
```

Open `model_runner.ipynb` in your editor, select `.venv/bin/python` as the notebook
kernel, and run the cells in order. The first model-loading cell downloads the
pretrained model if it is not already cached.

The notebook handles model loading, tokenization, and saving results. The forward
pass lives in `engine.py`.
