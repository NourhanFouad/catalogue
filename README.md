# catalogue | كتالوج — visual search over a product catalogue

Give it a photo of a garment and it returns the nearest items in the catalogue.
Built on **Fashion-MNIST** (MIT licence), with a classical descriptor and a
nearest-neighbour index, in numpy only.

| descriptor (test pass) | P@1 | P@10 | recall@20 | mAP@20 |
|---|---|---|---|---|
| **gradient + thumbnail + intensity, PCA-whitened (chosen on dev)** | **0.820** | **0.977** | **0.759** | **0.817** |
| random | 0.100 | 0.651 | 0.100 | 0.100 |

On dev, where the descriptor was chosen: raw pixels 0.230 P@1, descriptor
0.494, whitened descriptor 0.849. The whitening step is what turns a mediocre
descriptor into a usable one, which is the standard behaviour of linear
descriptors under cosine distance.

20,000 catalogue images indexed, 1,000 dev queries and 2,000 test queries, none
of which are in the index. Relevance is the Fashion-MNIST class label.

## How it works

1. **Descriptor** (`triage`-free, plain numpy): gradient-orientation histograms on
   a 4x4 grid with 8 orientations (128 values, captures the garment's shape),
   a 7x7 average-pooled thumbnail (49 values, coarse silhouette), and a 16-bin
   intensity histogram (brightness distribution). 193 values per image.
2. **Whitening:** PCA to 64 components fitted on the catalogue, then each
   component scaled to unit variance and every row L2-normalised. This removes
   the dominant brightness direction that otherwise drowns the shape signal.
3. **Index:** a single matrix product, `queries @ catalogue.T`, then top-k. No
   approximate index, because 20,000 x 193 fits in memory and exact search is
   fast at this size.

## Honest read

- **0.82 precision@1** is a real retrieval result and it is not state of the art:
  a trained CNN embedding gets well above 0.95 P@1 on Fashion-MNIST. The gain here
  comes from whitening a hand-built descriptor, not from learning features.
- **Fashion-MNIST is a stand-in for a catalogue**, not a catalogue. Real product
  photos have backgrounds, multiple angles, colour, and near-duplicates across
  SKUs, none of which this dataset has. The numbers describe this dataset.
- **Colour is absent** because the images are greyscale. Any real fashion search
  needs colour features, and the descriptor here cannot provide them.
- **Classes are coarse.** "shirt" and "pullover" and "coat" look alike at 28x28,
  and the confusion between them is most of the remaining error.
- **The test partition was scored once**, after the descriptor was chosen on the
  dev queries.

## Visual check

`python3 -m catalogue.demo --query 3 --k 5 --out matches.png` draws the query
beside its five nearest catalogue items with scores. The screenshot committed
with the project shows a trouser query returning five trousers at 0.76-0.80.

## Data

Fashion-MNIST (Zalando Research, MIT licence). The four IDX files are 30 MB, so
they are fetched rather than committed: `python3 data/fetch.py` downloads them
from `https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/`.

## Run it

```
pip install numpy pillow pytest
python3 data/fetch.py                                # 30 MB of Fashion-MNIST, once
python3 -m catalogue.evaluate                       # ~15 s, writes results.json
python3 -m catalogue.demo --query 3 --k 5 --out matches.png
python3 -m pytest -q                                # 7 tests
```

## Layout

- `catalogue/data.py` — IDX reader, splits, class names.
- `catalogue/features.py` — descriptor and PCA whitening.
- `catalogue/index.py` — cosine nearest-neighbour index.
- `catalogue/evaluate.py` — dev choice, one test pass, P@1/P@10/recall@20/mAP@20.
- `catalogue/demo.py` — query one image, draw the matches.
- `tests/test_catalogue.py` — file shapes, pooling, histogram normalisation, whitening, index ordering, metric maths.
