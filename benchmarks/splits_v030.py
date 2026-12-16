"""Fixed 64² CFDBench partition. Each training entry maps case number to frames."""

TRAIN = {
    "cylinder": {
        "bc": {5: 81, 10: 81, 20: 81},
        "prop": {54: 81, 64: 81, 69: 81},
        "geo": {3: 81, 11: 81, 18: 81},
    },
    "dam": {
        "bc": {4: 81, 15: 81, 25: 81, 40: 81},
        "prop": {121: 49},
        "geo": {173: 81, 185: 81, 196: 81},
    },
    "tube": {
        "bc": {0: 81, 2: 47, 3: 37, 4: 31, 5: 27},
        "prop": {70: 27, 80: 27, 90: 55, 110: 48},
        "geo": {150: 10, 155: 37, 156: 26},
    },
    "cavity": {
        "bc": {5: 16, 15: 26, 27: 44, 35: 57, 42: 78},
        "prop": {57: 32, 64: 51, 71: 75, 78: 81},
        "geo": {5: 37, 6: 43, 9: 60},
    },
}

# Test bc speeds interpolate training speeds. Test prop Re exceeds every
# training Re in the problem. Test geo changes position, size or aspect ratio.
TEST = {
    "cylinder": {"bc": [15], "prop": [71, 72], "geo": [15, 20]},
    "dam": {"bc": [10, 20], "prop": [160], "geo": [208, 219]},
    "tube": {"bc": [1], "prop": [130, 140], "geo": [172, 173]},
    "cavity": {"bc": [31, 39], "prop": [99, 113], "geo": [10, 11]},
}


def case_paths():
    """Yield (split, relative path) for both the native and packed datasets."""
    for problem, families in TRAIN.items():
        for family, numbers in families.items():
            for number in numbers:
                yield "train", f"{problem}/{family}/case{number:04d}"
        for family, numbers in TEST[problem].items():
            for number in numbers:
                split = "id" if family == "bc" else "ood_" + family
                yield split, f"{problem}/{family}/case{number:04d}"


def frame_start(case: str) -> int:
    """Native zero-based first frame. Cylinder starts in the developed wake.

    Every dam/prop pair in dam.zip has the same two array CRCs. Separate
    training (0..48) and evaluation (59..99) with a ten-frame buffer.
    """
    if case.startswith("cylinder/"):
        return 700
    return 59 if case == "dam/prop/case0160" else 0


def frame_count(case: str) -> int:
    """Number of consecutive frames to pack, including the conditioning frame."""
    problem, family, name = case.split("/")
    return TRAIN[problem][family].get(int(name.removeprefix("case")), 41)
