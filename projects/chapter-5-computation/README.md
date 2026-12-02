# PyTorch Device Timing and Checkpointing

Use a small PyTorch model to inspect parameters and buffers, match CPU and GPU predictions, and restore model and Adam state from a checkpoint. The timing experiments measure matrix multiplication and device transfers separately. [Open the notebook](chapter-5-computation.ipynb)

## Run locally

Run these commands from the repository root.

```sh
python -m pip install jupyter torch
jupyter notebook projects/chapter-5-computation/chapter-5-computation.ipynb
```

Run the notebook from top to bottom. It generates its own data, runs on CPU, and uses CUDA or Apple MPS when available.
