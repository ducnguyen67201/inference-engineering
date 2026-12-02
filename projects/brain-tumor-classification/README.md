# Brain MRI Classification

Compare scratch and concise PyTorch softmax regression on three tumor labels. The notebook explains cross-entropy and the gradient update, then tests how downsampling affects predictions. A patient-level split keeps each patient's slices together. Evaluation reports slice-level scores on the public research dataset. [Open the notebook](brain-tumor-classification.ipynb)

## Run locally

Run these commands from the repository root.

```sh
python -m pip install jupyter torch numpy pandas matplotlib h5py "Pillow>=9.1"
cd projects/brain-tumor-classification
python prepare_data.py
jupyter notebook brain-tumor-classification.ipynb
```

The preparation script downloads and checksums about 880 MB of archives on its first run, then scales and resizes the MRI slices to 32 × 32 pixels for the CPU experiment. Run the notebook cells from top to bottom to generate the plots and metrics. [Jun Cheng's brain tumor dataset v8](https://doi.org/10.6084/m9.figshare.1512427.v8) · [Dataset license, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
