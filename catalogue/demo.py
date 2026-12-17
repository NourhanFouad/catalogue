"""Visual check: query one image and draw its nearest catalogue matches.

python3 -m catalogue.demo --query 3 --k 5 --out matches.png
"""

import argparse
import pathlib

import numpy as np
from PIL import Image

from catalogue.data import LABELS, slice_of
from catalogue.features import Whitening, describe
from catalogue.index import Index


def contact_sheet(query, matches, labels, scores, path):
    """One row: the query, then the matches with their labels and scores."""
    scale = 4
    width = 28 * scale
    gap = 6
    height = width + 26
    sheet = Image.new("RGB", ((len(matches) + 1) * (width + gap) + gap, height + 2 * gap), "white")
    def paste(index, picture, caption):
        tile = Image.fromarray(picture).convert("RGB").resize((width, width), Image.NEAREST)
        sheet.paste(tile, (gap + index * (width + gap), gap))
        from PIL import ImageDraw
        ImageDraw.Draw(sheet).text((gap + index * (width + gap), gap + width + 4), caption, fill="black")
    paste(0, query, "query")
    for position, (picture, label, score) in enumerate(zip(matches, labels, scores), start=1):
        paste(position, picture, "%s %.2f" % (LABELS[label], score))
    sheet.save(path)
    return path


def run(query_index=3, k=5, index_size=20000, out="matches.png"):
    catalogue, catalogue_labels = slice_of(count=index_size)
    test, test_labels = slice_of(split="test", count=200)
    fit = Whitening(components=64).fit(describe(catalogue))
    index = Index(fit.transform(describe(catalogue)), catalogue_labels)
    query = test[query_index]
    neighbours, scores = index.search(fit.transform(describe(query[None, :])), k=k)
    matched = catalogue[neighbours[0]]
    path = contact_sheet(query, matched, catalogue_labels[neighbours[0]], scores[0], out)
    return {"query_label": LABELS[test_labels[query_index]],
            "match_labels": [LABELS[label] for label in catalogue_labels[neighbours[0]]],
            "scores": [round(float(score), 3) for score in scores[0]], "path": str(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=int, default=3)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", default="matches.png")
    args = parser.parse_args()
    result = run(query_index=args.query, k=args.k, out=args.out)
    print("query label: %s" % result["query_label"])
    for label, score in zip(result["match_labels"], result["scores"]):
        print("  %-12s %.3f" % (label, score))
    print("wrote %s" % result["path"])


if __name__ == "__main__":
    main()
