"""Fashion-MNIST (MIT licence) as a small image catalogue.

The four published IDX files are read directly, so the repo needs no framework
and no conversion step. Images stay uint8 in 28x28.
"""

import gzip
import pathlib
import struct

import numpy as np

FILES = {
    "train_images": "data/train-images-idx3-ubyte.gz",
    "train_labels": "data/train-labels-idx1-ubyte.gz",
    "test_images": "data/t10k-images-idx3-ubyte.gz",
    "test_labels": "data/t10k-labels-idx1-ubyte.gz",
}

LABELS = ("t-shirt", "trouser", "pullover", "dress", "coat",
          "sandal", "shirt", "sneaker", "bag", "ankle boot")


def _read(path, magic):
    with gzip.open(path, "rb") as handle:
        head = struct.unpack(">I", handle.read(4))[0]
        if head != magic:
            raise ValueError("unexpected magic %d in %s" % (head, path))
        dimensions = magic & 0xFF                       # IDX packs the rank in the magic
        shape = struct.unpack(">" + "I" * dimensions, handle.read(4 * dimensions))
        buffer = handle.read()
    return np.frombuffer(buffer, dtype=np.uint8).reshape(shape)


def images(root=".", split="train"):
    path = pathlib.Path(root) / FILES["%s_images" % split]
    return _read(path, 2051)


def labels(root=".", split="train"):
    path = pathlib.Path(root) / FILES["%s_labels" % split]
    return _read(path, 2049)


def slice_of(root=".", split="train", start=0, count=None):
    pictures = images(root, split)[start:start + count]
    tags = labels(root, split)[start:start + count]
    return pictures, tags
