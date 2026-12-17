"""Classical image descriptors: gradient orientation histograms plus a thumbnail.

A convolutional network would do better; this runs in numpy on a CPU and is
readable end to end, which is the point of the comparison.
"""

import numpy as np


def thumbnail(images, size=7):
    """Average pooling to a size x size grid: coarse shape, cheap and robust."""
    count = images.shape[0]
    step = images.shape[1] // size
    pooled = images.reshape(count, size, step, size, step).astype(np.float32).mean(axis=(2, 4))
    return pooled.reshape(count, size * size) / 255.0


def gradients(images):
    """Simple central-difference gradients, one pair per image."""
    pixels = images.astype(np.float32) / 255.0
    vertical = np.zeros_like(pixels)
    horizontal = np.zeros_like(pixels)
    vertical[:, 1:-1, :] = pixels[:, 2:, :] - pixels[:, :-2, :]
    horizontal[:, :, 1:-1] = pixels[:, :, 2:] - pixels[:, :, :-2]
    return vertical, horizontal


def orientation_histograms(images, cells=4, bins=8):
    """Histogram of gradient orientation per cell: the shape of the garment."""
    vertical, horizontal = gradients(images)
    magnitude = np.sqrt(vertical ** 2 + horizontal ** 2)
    angle = (np.arctan2(vertical, horizontal) + np.pi) / (2 * np.pi)      # 0..1
    count, rows, columns = images.shape
    cell_rows, cell_columns = rows // cells, columns // cells
    histograms = np.zeros((count, cells, cells, bins), dtype=np.float32)
    bin_index = np.minimum((angle * bins).astype(np.int32), bins - 1)
    for cell_row in range(cells):
        for cell_column in range(cells):
            row_slice = slice(cell_row * cell_rows, (cell_row + 1) * cell_rows)
            column_slice = slice(cell_column * cell_columns, (cell_column + 1) * cell_columns)
            weights = magnitude[:, row_slice, column_slice]
            indices = bin_index[:, row_slice, column_slice]
            for image in range(count):
                histograms[image, cell_row, cell_column] = np.bincount(
                    indices[image].ravel(), weights=weights[image].ravel(), minlength=bins)
    histograms = histograms.reshape(count, -1)
    norms = np.linalg.norm(histograms, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return histograms / norms


def intensity_histogram(images, bins=16):
    count = images.shape[0]
    out = np.zeros((count, bins), dtype=np.float32)
    for image in range(count):
        out[image] = np.histogram(images[image], bins=bins, range=(0, 256))[0]
    return out / 255.0


def describe(images, cells=4, bins=8, thumb=7):
    """The full descriptor: gradient orientation, thumbnail, intensity histogram."""
    return np.hstack([orientation_histograms(images, cells=cells, bins=bins),
                      thumbnail(images, size=thumb),
                      intensity_histogram(images)]).astype(np.float32)


class Whitening:
    """PCA with variance normalisation: the standard trick that makes a linear
    descriptor behave far better for nearest-neighbour retrieval."""

    def __init__(self, components=64, epsilon=1e-6):
        self.components = components
        self.epsilon = epsilon

    def fit(self, features):
        mean = features.mean(axis=0)
        centred = features - mean
        _, singular, vt = np.linalg.svd(centred, full_matrices=False)
        keep = min(self.components, vt.shape[0])
        scale = singular[:keep] / np.sqrt(len(features))
        self.mean = mean
        self.basis = vt[:keep].T
        self.scale = np.maximum(scale, self.epsilon)
        return self

    def transform(self, features):
        projected = (features - self.mean) @ self.basis
        whitened = projected / self.scale
        norms = np.linalg.norm(whitened, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (whitened / norms).astype(np.float32)
