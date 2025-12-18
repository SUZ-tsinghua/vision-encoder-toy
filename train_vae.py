import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from vae import VAE


def loss_function(recon_x, x, mu, logvar):
    BCE = torch.nn.functional.binary_cross_entropy(
        recon_x, x.view(-1, 784), reduction="sum"
    )
    # see Appendix B from VAE paper:
    # Kingma and Welling. Auto-Encoding Variational Bayes. ICLR, 2014
    # https://arxiv.org/abs/1312.6114
    # 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD


def train(epoch, model, train_loader, optimizer, device):
    model.train()
    train_loss = 0
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data)
        loss = loss_function(recon_batch, data, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()

    print(
        f"====> Epoch: {epoch} Average loss: {train_loss / len(train_loader.dataset):.4f}"
    )


def visualize_latent_space(model, test_loader, device):
    model.eval()
    all_z = []
    all_labels = []

    with torch.no_grad():
        for i, (data, labels) in enumerate(test_loader):
            data = data.to(device)
            mu, logvar = model.encode(data.view(-1, 784))
            z = mu
            all_z.append(z.cpu().numpy())
            all_labels.append(labels.numpy())

    all_z = np.concatenate(all_z, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    from sklearn.manifold import TSNE

    print("Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=42)
    subset_indices = np.random.choice(len(all_z), 2000, replace=False)
    z_subset = all_z[subset_indices]
    labels_subset = all_labels[subset_indices]

    z_embedded = tsne.fit_transform(z_subset)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        z_embedded[:, 0], z_embedded[:, 1], c=labels_subset, cmap="tab10", alpha=0.6
    )
    plt.colorbar(scatter)
    plt.title("t-SNE visualization of VAE Latent Space")
    plt.savefig("latent_space.png")
    print("Saved latent_space.png")


def main():
    batch_size = 128
    epochs = 10
    seed = 1
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kwargs = {"num_workers": 1, "pin_memory": True} if device.type == "cuda" else {}
    train_loader = DataLoader(
        datasets.MNIST(
            "./data", train=True, download=True, transform=transforms.ToTensor()
        ),
        batch_size=batch_size,
        shuffle=True,
        **kwargs,
    )

    test_loader = DataLoader(
        datasets.MNIST("./data", train=False, transform=transforms.ToTensor()),
        batch_size=batch_size,
        shuffle=True,
        **kwargs,
    )

    model = VAE().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, epochs + 1):
        train(epoch, model, train_loader, optimizer, device)

    visualize_latent_space(model, test_loader, device)


if __name__ == "__main__":
    main()
