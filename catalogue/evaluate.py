"""Retrieval evaluation: choose the descriptor on held-out training images,
then score the test partition once.

Queries are never in the index. Relevance is the Fashion-MNIST class, which is
the catalogue's own label, not something this project invented.
"""

import json
import pathlib

import numpy as np

from catalogue.data import LABELS, slice_of
from catalogue.features import Whitening, describe
from catalogue.index import Index

INDEX_SIZE = 20000
DEV_QUERIES = 1000
TEST_QUERIES = 2000


def metrics(neighbours, query_labels, catalogue_labels, k=20):
    hits_at_1, hits_at_10, recall_at_20, average_precision = 0, 0, 0.0, 0.0
    for row, label in enumerate(query_labels):
        found = catalogue_labels[neighbours[row, :k]]
        matches = found == label
        hits_at_1 += int(matches[0])
        hits_at_10 += int(matches[:10].any())
        recall_at_20 += matches.sum() / k
        if matches.any():
            positions = np.flatnonzero(matches) + 1
            average_precision += float(np.mean(np.arange(1, len(positions) + 1) / positions))
    total = len(query_labels)
    return {"precision_at_1": round(hits_at_1 / total, 4),
            "precision_at_10": round(hits_at_10 / total, 4),
            "recall_at_20": round(recall_at_20 / total, 4),
            "map_at_20": round(average_precision / total, 4)}


def evaluate(descriptor, queries, query_labels, catalogue, catalogue_labels, k=20):
    index = Index(descriptor(catalogue), catalogue_labels)
    neighbours, _ = index.search(descriptor(queries), k=k)
    return metrics(neighbours, query_labels, catalogue_labels, k=k)


def run():
    catalogue, catalogue_labels = slice_of(count=INDEX_SIZE)
    dev, dev_labels = slice_of(start=INDEX_SIZE, count=DEV_QUERIES)
    test, test_labels = slice_of(split="test", count=TEST_QUERIES)

    raw = lambda pictures: (pictures.reshape(len(pictures), -1).astype(np.float32) / 255.0)
    description = describe
    whitened = None

    dev_scores = {}
    dev_scores["raw_pixels"] = evaluate(raw, dev, dev_labels, catalogue, catalogue_labels)
    dev_scores["descriptor"] = evaluate(description, dev, dev_labels, catalogue, catalogue_labels)
    fit = Whitening(components=64).fit(description(catalogue))
    dev_scores["descriptor_whitened"] = evaluate(
        lambda pictures: fit.transform(description(pictures)), dev, dev_labels,
        catalogue, catalogue_labels)

    chosen = max(dev_scores, key=lambda name: dev_scores[name]["map_at_20"])
    if chosen == "raw_pixels":
        final = raw
    elif chosen == "descriptor":
        final = description
    else:
        final = lambda pictures: fit.transform(description(pictures))

    random_baseline = {"precision_at_1": round(1 / len(LABELS), 4),
                       "precision_at_10": round(1 - (1 - 1 / len(LABELS)) ** 10, 4),
                       "recall_at_20": round(1 / len(LABELS), 4),
                       "map_at_20": round(1 / len(LABELS), 4)}
    test_scores = evaluate(final, test, test_labels, catalogue, catalogue_labels)
    return {"index": len(catalogue), "dev_queries": len(dev), "test_queries": len(test),
            "classes": len(LABELS), "chosen": chosen, "dev": dev_scores,
            "test": test_scores, "random_baseline": random_baseline}


def main():
    result = run()
    print("Fashion-MNIST catalogue · %d indexed · %d dev queries · %d test queries"
          % (result["index"], result["dev_queries"], result["test_queries"]))
    print("\ndev (model chosen here):")
    print("  %-22s %8s %8s %8s %8s" % ("descriptor", "P@1", "P@10", "R@20", "mAP@20"))
    for name, row in result["dev"].items():
        print("  %-22s %8.3f %8.3f %8.3f %8.3f" % (name, row["precision_at_1"],
                                                   row["precision_at_10"], row["recall_at_20"],
                                                   row["map_at_20"]))
    print("\nchosen on dev: %s" % result["chosen"])
    print("\ntest (one pass):")
    print("  %-22s %8s %8s %8s %8s" % ("descriptor", "P@1", "P@10", "R@20", "mAP@20"))
    row = result["test"]
    print("  %-22s %8.3f %8.3f %8.3f %8.3f" % (result["chosen"], row["precision_at_1"],
                                               row["precision_at_10"], row["recall_at_20"],
                                               row["map_at_20"]))
    base = result["random_baseline"]
    print("  %-22s %8.3f %8.3f %8.3f %8.3f" % ("random", base["precision_at_1"],
                                               base["precision_at_10"], base["recall_at_20"],
                                               base["map_at_20"]))
    pathlib.Path("results.json").write_text(json.dumps(result, indent=2))
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
