"""Train a tiny CNN to classify generated circles and squares."""

from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

SEED = 42
IMAGE_SIZE = 32
CLASSES = ["Circle", "Square"]
OUT = Path("outputs")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_image(label: int) -> np.ndarray:
    """Draw one noisy circle (0) or square (1) on a 32×32 canvas."""
    image = np.random.normal(0.05, 0.025, (IMAGE_SIZE, IMAGE_SIZE)).clip(0, 1)
    center_x, center_y = np.random.randint(9, 23, size=2)
    radius = np.random.randint(5, 8)
    yy, xx = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
    if label == 0:
        mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius ** 2
    else:
        mask = (np.abs(xx - center_x) <= radius) & (np.abs(yy - center_y) <= radius)
    image[mask] = np.random.uniform(0.7, 1.0)
    return image.astype(np.float32)


class ShapeDataset(Dataset):
    def __init__(self, count: int):
        self.labels = np.array([i % 2 for i in range(count)], dtype=np.int64)
        np.random.shuffle(self.labels)
        self.images = np.stack([make_image(label) for label in self.labels])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.from_numpy(self.images[index]).unsqueeze(0), int(self.labels[index])


class ShapeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(32, 2)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def main() -> None:
    set_seed()
    OUT.mkdir(exist_ok=True)
    train_loader = DataLoader(ShapeDataset(1000), batch_size=64, shuffle=True)
    test_set = ShapeDataset(240)
    test_loader = DataLoader(test_set, batch_size=64)
    model = ShapeCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()
    losses, accuracies = [], []

    for epoch in range(1, 13):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                correct += (model(images).argmax(1) == labels).sum().item()
                total += len(labels)
        losses.append(running_loss / len(train_loader.dataset))
        accuracies.append(correct / total)
        print(f"Epoch {epoch:02d}/12 | loss: {losses[-1]:.4f} | test accuracy: {accuracies[-1]:.1%}")

    model.eval()
    with torch.no_grad():
        images, labels = next(iter(test_loader))
        predictions = model(images).argmax(1)

    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for ax, image, label, prediction in zip(axes.flat, images[:10], labels[:10], predictions[:10]):
        correct = label == prediction
        ax.imshow(image.squeeze(), cmap="magma", vmin=0, vmax=1)
        ax.set_title(f"Pred: {CLASSES[prediction]}\nActual: {CLASSES[label]}",
                     color="#138a36" if correct else "#d62828", fontsize=9)
        ax.axis("off")
    fig.suptitle("CNN predictions on unseen shape images", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "predictions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    epochs = range(1, 13)
    axes[0].plot(epochs, losses, marker="o", color="#6c63ff")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].plot(epochs, np.array(accuracies) * 100, marker="o", color="#00a878")
    axes[1].set(title="Test accuracy", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(45, 105))
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "training_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\\nFinal test accuracy: {accuracies[-1]:.1%}")
    print(f"Saved output images in: {OUT.resolve()}")


if __name__ == "__main__":
    main()
