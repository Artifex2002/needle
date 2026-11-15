
import sys

sys.path.append("../python")
import needle as ndl
import needle.nn as nn
import numpy as np
import time
import os


np.random.seed(0)


def ResidualBlock(dim, hidden_dim, norm=nn.BatchNorm1d, drop_prob=0.1):
    return nn.Sequential(
        nn.Residual(
            nn.Sequential(
                nn.Linear(dim, hidden_dim),
                norm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(drop_prob),
                nn.Linear(hidden_dim, dim),
                norm(dim),
            )
        ),
        nn.ReLU(),
    )


def MLPResNet(
    dim,
    hidden_dim=100,
    num_blocks=3,
    num_classes=10,
    norm=nn.BatchNorm1d,
    drop_prob=0.1,
):
    layers = [
        nn.Linear(dim, hidden_dim),
        nn.ReLU(),
    ]

    for _ in range(num_blocks):
        layers.append(
            ResidualBlock(
                dim=hidden_dim,
                hidden_dim=hidden_dim // 2,
                norm=norm,
                drop_prob=drop_prob,
            )
        )

    layers.append(nn.Linear(hidden_dim, num_classes))

    return nn.Sequential(*layers)


def epoch(dataloader, model, opt=None):
    np.random.seed(4)

    if opt is not None:
        model.train()
    else:
        model.eval()

    loss_fn = nn.SoftmaxLoss()

    total_correct = 0
    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in dataloader:
        # Flatten each image into a vector, e.g. (B, 28, 28, 1) -> (B, 784)
        batch_size = batch_x.shape[0]
        batch_x = batch_x.reshape((batch_size, -1))

        # Forward pass
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)

        # Update parameters only during training
        if opt is not None:
            opt.reset_grad()
            loss.backward()
            opt.step()

        # Calculate predictions and classification accuracy
        predictions = np.argmax(logits.numpy(), axis=1)
        labels = batch_y.numpy().reshape(-1)

        total_correct += np.sum(predictions == labels)
        total_loss += float(loss.numpy()) * batch_size
        total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0

    error_rate = 1.0 - total_correct / total_samples
    average_loss = total_loss / total_samples

    return float(error_rate), float(average_loss)


def train_mnist(
    batch_size=100,
    epochs=10,
    optimizer=ndl.optim.Adam,
    lr=0.001,
    weight_decay=0.001,
    hidden_dim=100,
    data_dir="data",
):
    np.random.seed(4)

    # File paths
    train_images = os.path.join(data_dir, "train-images-idx3-ubyte.gz")
    train_labels = os.path.join(data_dir, "train-labels-idx1-ubyte.gz")
    test_images = os.path.join(data_dir, "t10k-images-idx3-ubyte.gz")
    test_labels = os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz")

    # Datasets
    train_dataset = ndl.data.MNISTDataset(
        train_images,
        train_labels,
    )
    test_dataset = ndl.data.MNISTDataset(
        test_images,
        test_labels,
    )

    # Data loaders
    train_dataloader = ndl.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    test_dataloader = ndl.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    # Model: MNIST images contain 28 * 28 = 784 input features
    model = MLPResNet(
        dim=784,
        hidden_dim=hidden_dim,
        num_blocks=3,
        num_classes=10,
    )

    # Optimizer
    opt = optimizer(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    train_err = 0.0
    train_loss = 0.0
    test_err = 0.0
    test_loss = 0.0

    for epoch_idx in range(epochs):
        start_time = time.time()

        train_err, train_loss = epoch(
            train_dataloader,
            model,
            opt,
        )

        test_err, test_loss = epoch(
            test_dataloader,
            model,
        )

        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch_idx + 1}/{epochs}: "
            f"train_err={train_err:.4f}, "
            f"train_loss={train_loss:.4f}, "
            f"test_err={test_err:.4f}, "
            f"test_loss={test_loss:.4f}, "
            f"time={elapsed:.2f}s"
        )

    return train_err, train_loss, test_err, test_loss


if __name__ == "__main__":
    train_mnist(data_dir="../data")

