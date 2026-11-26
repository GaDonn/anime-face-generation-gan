# Anime Face Generation with GANs

A deep learning university project that generates 64 × 64 RGB anime faces using a Generative Adversarial Network (GAN) in PyTorch.

- **Course:** Deep Learning
- **University:** University of Oulu, Finland
- **Year:** 2022
- **Author:** Gabriele Donno

## Project goal

The goal was to train a generator to create anime faces from random noise. A discriminator learns to distinguish real images from generated images. Both networks are trained together.

The project uses a DCGAN-style architecture with convolutional and transposed convolutional layers, batch normalization and Adam optimization. It also experiments with noisy labels sampled from a Beta distribution and a mean squared error (MSE) loss.

## Original results (2022)

The original notebook contains logs and image grids for nine completed epochs of a planned ten-epoch run. The final epoch is not documented in the available archive. The original run used 288 batches per epoch according to its saved progress logs.

| Setting | Value |
| --- | --- |
| Image size | 64 × 64, RGB |
| Latent vector size | 128 |
| Batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0.0002 |
| Adam betas | (0.5, 0.999) |
| Loss | MSE with Beta-distributed label noise |
| Planned epochs | 10 |
| Logged completed epochs | 9 |

### Generated samples

These are original image grids saved in the 2022 notebook. They are not new results. The original display code did not undo normalization before plotting, so some pixel values were clipped. The images are preserved as they were displayed.

**Epoch 9**

![Original generated samples after epoch 9](results/epoch-09.png)

Earlier samples: [epoch 1](results/epoch-01.png) · [epoch 5](results/epoch-05.png).

The generated faces have recognizable structures, but they are still noisy and contain visual artifacts. The training losses also fluctuate. The project does not report FID, other image-quality metrics, or an independent evaluation of generated image diversity. The [training log](results/training-log.csv) contains the original rounded loss and score values from the last batch of each completed epoch, not epoch averages.

## Repository structure

```text
anime_face_gan.ipynb      # Dataset, networks, training and visualization
requirements.txt         # Python dependencies
results/
  epoch-01.png            # Original generated image grids
  epoch-05.png
  epoch-09.png
  training-log.csv       # Values extracted from the original notebook
.gitignore
README.md
```

## How to run

1. Install Python and create a virtual environment in the repository folder:

   ```bash
   python -m venv .venv
   ```

   Activate it on Windows (PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS or Linux:

   ```bash
   source .venv/bin/activate
   ```

2. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

   For GPU training, install a compatible PyTorch and Torchvision build following the [official PyTorch instructions](https://pytorch.org/get-started/locally/). A GPU is recommended. The original package versions are not known; the requirements file lists dependencies, not a locked environment.

3. Download the [Anime Face Dataset used in the course](https://www.kaggle.com/lunarwhite/anime-face-dataset-ntumlds). Extract the individual image files directly into an `images/` folder next to the notebook. The dataset is not included in this repository. Check the dataset provider's terms before downloading or reusing it.

4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `anime_face_gan.ipynb` and run the cells in order. The notebook creates `faces.csv`, uses the GPU if CUDA is available, and trains for ten epochs by default. Reduce the batch size and number of epochs for a quick test. Each training epoch saves an image grid to `generated/` and model weights to `checkpoint/`. These local files are ignored by Git.

## About this version

This is a cleaned version of the original 2022 coursework, not a new research project. The model architectures, loss calculations, optimizer settings and core training loop are kept from the original work. The notebook has been reorganized, with short section headings in place of the course instructions. File loading, RGB conversion, device handling, progress display, image display and the loss plot labels have been adjusted. Historical outputs have been moved out of the notebook; three original grids and the nine logged epochs are included separately.

The dataset, exact training environment and trained weights were not present in the archive. The cleaned notebook was smoke-tested on CPU with two synthetic images, a batch size of two and one training epoch. Full training on the original dataset was not repeated. Exact reproduction of the saved results is not guaranteed.

This project was developed as part of a university course using course-provided guidance and starter material. It is shared as an educational project, not a production image-generation system.
