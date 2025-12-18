# Vision Encoder Toy (VAE)

A simple unsupervised Variational Autoencoder (VAE) implementation for the MNIST dataset. This project demonstrates how to train a VAE in an unsupervised manner to encode handwritten digits and visualizes the latent space.

**This is my first project using Google Antigravity!** 🚀

## Project Structure

- `vae.py`: Defines the VAE model architecture.
- `train_vae.py`: Script to train the model and generate the latent space visualization.

## Setup and Usage

This project uses `uv` for dependency management.

1.  **Install dependencies:**

    ```bash
    uv sync
    ```

2.  **Run the training script:**

    ```bash
    uv run train_vae.py
    ```

    This will train the VAE for 20 epochs and save the latent space visualization to `latent_space.png`.

## Visualization

As the training is **unsupervised**, the model learns to cluster similar digits together without seeing their labels. Below is the t-SNE visualization of the learned hidden states:

![Latent Space Visualization](latent_space.png)