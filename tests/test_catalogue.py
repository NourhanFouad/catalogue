import numpy as np
import pytest

from catalogue.data import LABELS, images, labels, slice_of
from catalogue.evaluate import metrics
from catalogue.features import Whitening, describe, orientation_histograms, thumbnail
from catalogue.index import Index


def test_idx_files_load_with_expected_shapes():
    pictures, tags = slice_of(count=10)
    assert pictures.shape == (10, 28, 28)
    assert pictures.dtype == np.uint8
    assert tags.shape == (10,)
    assert set(np.unique(tags)) <= set(range(len(LABELS)))
    assert images(split="test").shape[0] == 10000
    assert labels(split="test").shape[0] == 10000


def test_thumbnail_averages_pixels():
    picture = np.zeros((1, 28, 28), dtype=np.uint8)
    picture[0, :14, :14] = 255
    pooled = thumbnail(picture, size=2)
    assert pooled.shape == (1, 4)
    assert pooled[0, 0] == pytest.approx(1.0)
    assert pooled[0, 3] == pytest.approx(0.0)


def test_orientation_histograms_are_normalised():
    pictures, _ = slice_of(count=4)
    histograms = orientation_histograms(pictures)
    assert histograms.shape == (4, 4 * 4 * 8)
    assert np.allclose(np.linalg.norm(histograms, axis=1), 1.0, atol=1e-5)


def test_descriptor_shape_is_stable():
    pictures, _ = slice_of(count=3)
    features = describe(pictures)
    assert features.shape[0] == 3
    assert features.shape[1] == 4 * 4 * 8 + 49 + 16


def test_whitening_normalises_rows_and_is_fitted_on_the_catalogue():
    pictures, _ = slice_of(count=50)
    features = describe(pictures)
    whitening = Whitening(components=8).fit(features)
    transformed = whitening.transform(features)
    assert transformed.shape == (50, 8)
    assert np.allclose(np.linalg.norm(transformed, axis=1), 1.0, atol=1e-5)
    unseen = whitening.transform(describe(pictures[:3]))
    assert unseen.shape == (3, 8)


def test_index_returns_the_closest_vector_first():
    vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    index = Index(vectors, [0, 0, 1])
    order, scores = index.search(np.array([[1.0, 0.0]], dtype=np.float32), k=2)
    assert order[0].tolist() == [0, 1]
    assert scores[0, 0] >= scores[0, 1]


def test_metrics_on_hand_numbers():
    # Two queries, two catalogue items: each query's first neighbour is relevant
    # and its second is not, so P@1 is 1.0, recall@k is 1/2, and the first hit
    # sits at rank 1 for both queries.
    neighbours = np.array([[0, 1], [1, 0]])
    score = metrics(neighbours, np.array([0, 1]), np.array([0, 1]), k=2)
    assert score["precision_at_1"] == pytest.approx(1.0)
    assert score["precision_at_10"] == pytest.approx(1.0)
    assert score["recall_at_20"] == pytest.approx(0.5)
    assert score["map_at_20"] == pytest.approx(1.0)
