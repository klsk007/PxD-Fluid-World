"""Pack native prefixes from the v0.2 split for transfer from a local machine."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from splits_v020 import case_paths


def pack(root, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        for split, name in case_paths():
            source = root / name
            prefix = f"data/cfdbench/{name}"
            archive.write(source / "case.json", f"{prefix}/case.json")
            shape = None
            for component in ("u.npy", "v.npy"):
                values = np.load(source / component, mmap_mode="r")
                subset = values[: 81 if split == "train" else 41]
                if shape is not None and values.shape != shape:
                    raise ValueError(f"Unmatched components in {source}")
                shape = values.shape
                if (
                    shape[1:] != (64, 64)
                    or len(subset) < (3 if split == "train" else 41)
                    or not np.isfinite(subset).all()
                ):
                    raise ValueError(f"Invalid field in {source / component}")
                with archive.open(f"{prefix}/{component}", "w") as stream:
                    np.save(stream, subset, allow_pickle=False)
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/cfdbench"))
    parser.add_argument("--output", type=Path, default=Path("data/v020_cases.zip"))
    args = parser.parse_args()
    pack(args.root, args.output)
