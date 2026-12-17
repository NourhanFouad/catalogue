"""Download the four Fashion-MNIST IDX files (MIT licence) into data/.

The files are 30 MB, so they are not committed: run this once, then the rest of
the project works offline.
"""

import pathlib
import urllib.request

BASE = ("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
        "master/data/fashion/")
FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


def main():
    target = pathlib.Path(__file__).resolve().parent
    for name in FILES:
        destination = target / name
        if destination.exists():
            print("have %s" % name)
            continue
        print("fetching %s" % name)
        urllib.request.urlretrieve(BASE + name, destination)
    print("done: %s" % target)


if __name__ == "__main__":
    main()
