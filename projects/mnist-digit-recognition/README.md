# MNIST Check Scanner

A LeNet-style PyTorch CNN recognizes digits in a simulated check-scanning demo. The interface shows the amount, the digit passed to the CNN, the class probabilities, and the convolution feature maps.

## Run locally

Run these commands from the repository root.

```sh
python -m pip install jupyter torch torchvision numpy matplotlib "Pillow>=9.1"
cd projects/mnist-digit-recognition
jupyter notebook mnist-digit-recognition.ipynb
```

Run the notebook cells from top to bottom. The first run downloads MNIST and saves the trained weights locally. Open the demo from the final cell and choose **Play check scanner**. [Training notebook](mnist-digit-recognition.ipynb) · [Scanner video](assets/check-scanner.mp4)

The classifier reached **98.61% accuracy on 10,000 held-out MNIST digits**. The browser demo was also checked on five simulated checks.

## Media attribution

The demo clips and screenshot adapt MNIST digits by Yann LeCun, Corinna Cortes, and Christopher J. C. Burges. The media assets are shared under CC BY-SA 3.0. [MNIST source and attribution](https://www.tensorflow.org/datasets/catalog/mnist) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
