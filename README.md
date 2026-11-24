# Inference Engineering

Practice projects for learning inference engineering from first principles, starting with the fundamentals of training and evaluating models.

## Projects

### Housing price regression

Train a price predictor on Ames housing sales. The notebook implements the same linear model with PyTorch's built-in layer and SGD optimizer, then writes out the forward pass and parameter updates by hand. It uses an 80/20 train/test split and a separate synthetic experiment to show how L2 weight decay affects overfitting.

[Housing price regression notebook](projects/housing-price-regression/housing-price-regression.ipynb)

## Run locally

```bash
python -m pip install jupyter pandas torch matplotlib
jupyter notebook projects/housing-price-regression/housing-price-regression.ipynb
```

Run the cells from top to bottom. The notebook can run on CPU and downloads the Ames dataset from its original source when needed. [Dean De Cock's Ames Housing dataset and paper](https://jse.amstat.org/v19n3/decock.pdf)
