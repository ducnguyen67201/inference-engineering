# Inference Engineering

Practice projects for learning inference engineering from first principles, starting with the fundamentals of training and evaluating models.

<a name="featured-project"></a>

## Featured projects

<!-- Add new featured projects at the top of this section. -->

### GPT Inference Lab — first Transformer inference

Train three roughly 2-million-parameter GPTs on TinyStories and stream their continuations side by side over a WebSocket. The notebook compares multi-head, grouped-query, and multi-query attention across uncached, cached, and batched decoding.

On an Apple M4 Max, four-request batching delivered about **3.8×** the aggregate throughput of cached serial decoding. Multi-query attention used **one-eighth** of the multi-head KV cache memory.

![First GPT inference run showing three continuations, first-token latency, and decode rates for MHA, GQA, and MQA](projects/gpt-inference-lab/assets/first-inference.png)

[Project and setup](projects/gpt-inference-lab/README.md) · [Training and benchmark notebook](projects/gpt-inference-lab/gpt_inference_lab.ipynb)

### Attention Lab — visualizing attention in 3D

Train a single attention head from scratch with PyTorch tensors. The notebook works through one query–key matrix multiplication, then visualizes the update to **books** in “Alice took seven books.” In this synthetic example, its attention weight on **seven** rises from 25.0% to 97.7% after training.

![Before and after training, the books vector shifts toward its target in a 3D attention plot](projects/attention-lab/assets/attention-3d.png)

[Attention Lab notebook](projects/attention-lab/attention-lab.ipynb)

### Sequence Lab — streaming RNN chat

Train a 2.29 million-parameter vanilla RNN on 12,000 public dialogues, then compare six decoding strategies in a WebSocket chat. The Chapter 8 notebook covers byte-level BPE, overlapping training windows, and held-out evaluation. The demo shows how a small recurrent model can lose coherence over several turns.

![The Sequence Lab prototype streaming a multi-turn conversation with greedy decoding](projects/tiny-llm-chat/assets/sequence-lab-demo.png)

[Project and setup](projects/tiny-llm-chat/README.md) · [Training notebook](projects/tiny-llm-chat/tiny_llm_chat.ipynb)

### Real-time check detection using a convolutional neural network

A LeNet-style PyTorch CNN reads handwritten amounts as simulated checks move past a scan guide. The demo finds the amount field, classifies each digit, and shows the amount, model input, class probabilities, and convolution feature maps as the clip loops.

The notebook reports **98.61% accuracy on 10,000 held-out MNIST digits**. The scanner was also verified on five simulated checks during playback.

![A moving sample check and the CNN's matching $4.72 prediction, with class probabilities and convolution feature maps](projects/mnist-digit-recognition/assets/check-scanner-demo.jpg)

[Training notebook](projects/mnist-digit-recognition/mnist-digit-recognition.ipynb) · [Scanner video](projects/mnist-digit-recognition/assets/check-scanner.mp4)

The demo clips and screenshot adapt MNIST digits by Yann LeCun, Corinna Cortes, and Christopher J. C. Burges. These media assets are shared under CC BY-SA 3.0. [MNIST source and attribution](https://www.tensorflow.org/datasets/catalog/mnist) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

## Projects

### Housing price regression

Train a price predictor on Ames housing sales. The notebook implements the same linear model with PyTorch's built-in layer and SGD optimizer, then writes out the forward pass and parameter updates by hand. It uses an 80/20 train/test split and a separate synthetic experiment to show how L2 weight decay affects overfitting.

[Housing price regression notebook](projects/housing-price-regression/housing-price-regression.ipynb)

### Brain MRI tumor type classification

Compare scratch and concise PyTorch softmax regression on three tumor labels. The notebook explains entropy, cross-entropy, and the gradient update, then shows labeled predictions and tests a simulated drop in image resolution. The patient-level split keeps each patient's slices in a single split. The notebook reports slice-level scores on a public research dataset.

[Brain MRI classification notebook](projects/brain-tumor-classification/brain-tumor-classification.ipynb)

### Chapter 5 computation lab

Train a tiny PyTorch model, check how buffers move with it, save and reload its state, and resume Adam training from a checkpoint. Compare CPU and GPU prediction results, then benchmark matrix multiplication and device transfers separately.

[Chapter 5 computation notebook](projects/chapter-5-computation/chapter-5-computation.ipynb)

## Run locally

### Real-time check detection

```bash
python -m pip install jupyter torch torchvision numpy matplotlib "Pillow>=9.1"
cd projects/mnist-digit-recognition
jupyter notebook mnist-digit-recognition.ipynb
```

Run the notebook cells from top to bottom. The first run downloads MNIST and saves the trained weights locally. Open the demo from the final cell and choose **Play check scanner**.

### Housing price regression

```bash
python -m pip install jupyter pandas torch matplotlib
jupyter notebook projects/housing-price-regression/housing-price-regression.ipynb
```

Run the cells from top to bottom. The notebook can run on CPU and downloads the Ames dataset from its original source when needed. [Dean De Cock's Ames Housing dataset and paper](https://jse.amstat.org/v19n3/decock.pdf)

### Brain MRI tumor type classification

```bash
python -m pip install jupyter torch numpy pandas matplotlib h5py "Pillow>=9.1"
cd projects/brain-tumor-classification
python prepare_data.py
jupyter notebook brain-tumor-classification.ipynb
```

The preparation script downloads and checksums about 880 MB of source archives on its first run. It scales the original MRI slices and resizes them to 32 × 32 grayscale pixels for the CPU exercise. Run the notebook cells from top to bottom to generate the plots and metrics. [Jun Cheng's brain tumor dataset v8](https://doi.org/10.6084/m9.figshare.1512427.v8) · [Dataset license, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### Chapter 5 computation lab

```bash
python -m pip install jupyter torch
jupyter notebook projects/chapter-5-computation/chapter-5-computation.ipynb
```

Run the cells from top to bottom. The lab generates its own data, runs on CPU, and uses CUDA or Apple MPS when available.
