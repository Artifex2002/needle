from typing import List, Optional
from ..data_basic import Dataset
import numpy as np
import gzip
import struct


def parse_mnist(image_filename, label_filename):
    with gzip.open(label_filename, 'rb') as label_file:
        magic_num_labels, num_items = struct.unpack('>II', label_file.read(8))
        y = np.frombuffer(label_file.read(), dtype=np.uint8)

    with gzip.open(image_filename, 'rb') as image_file:
        magic_num_images, num_images, rows, cols = struct.unpack('>IIII', image_file.read(16))
        X_raw = np.frombuffer(image_file.read(), dtype=np.uint8)
    X = X_raw.astype(np.float32) / 255.0
    X = X.reshape(num_images, rows * cols)
    return X, y


class MNISTDataset(Dataset):
    def __init__(
        self,
        image_filename: str,
        label_filename: str,
        transforms: Optional[List] = None,
    ):
        ### BEGIN YOUR SOLUTION
        super().__init__(transforms)
        self.X, self.y = parse_mnist(image_filename, label_filename)
        ### END YOUR SOLUTION

    def __getitem__(self, index) -> object:
        ### BEGIN YOUR SOLUTION
        X, y = self.X[index], self.y[index]
        if self.transforms:
            # transforms expect H x W x C images
            imgs = X.reshape(-1, 28, 28, 1)
            imgs = np.stack([self.apply_transforms(img) for img in imgs])
            X = imgs.reshape(X.shape)
        return X, y
        ### END YOUR SOLUTION

    def __len__(self) -> int:
        ### BEGIN YOUR SOLUTION
        return self.X.shape[0]
        ### END YOUR SOLUTION
