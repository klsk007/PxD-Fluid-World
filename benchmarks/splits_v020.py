"""Explicit case-level split. Numbers refer to native caseXXXX directory suffixes."""

SPLIT = {
    "tube": {
        "train": {"bc": [0, 2, 3, 4, 5], "prop": [70, 80, 90, 110], "geo": [150, 155, 156]},
        "id": {"bc": [1], "prop": [100]},
        "ood_prop": {"prop": [130, 140]},
        "ood_geo": {"geo": [168, 172]},
    },
    "cavity": {
        "train": {"bc": [5, 15, 27, 35, 42], "prop": [57, 64, 71, 78], "geo": [5, 6, 9]},
        "id": {"bc": [31, 39]},
        "ood_prop": {"prop": [99, 113]},
        "ood_geo": {"geo": [10, 11]},
    },
}


def case_paths():
    for problem, splits in SPLIT.items():
        for split, subsets in splits.items():
            for subset, indices in subsets.items():
                for index in indices:
                    yield split, f"{problem}/{subset}/case{index:04d}"
