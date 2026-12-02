# Ames Housing Price Regression

Fit a linear price predictor on Ames housing sales. The notebook implements the forward pass and parameter updates by hand, then compares with PyTorch's built-in layer and SGD optimizer. It uses an 80/20 train/test split and a separate synthetic experiment to measure the effect of L2 weight decay. [Open the notebook](housing-price-regression.ipynb)

## Run locally

Run these commands from the repository root.

```sh
python -m pip install jupyter pandas torch matplotlib
jupyter notebook projects/housing-price-regression/housing-price-regression.ipynb
```

Run the cells from top to bottom. The notebook runs on CPU and downloads the Ames dataset on first use. [Dataset and paper by Dean De Cock](https://jse.amstat.org/v19n3/decock.pdf)
