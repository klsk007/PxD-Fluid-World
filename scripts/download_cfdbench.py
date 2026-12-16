"""Download selected interpolated CFDBench archives and unpack only requested cases."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

PROBLEMS = ("cavity", "tube", "dam", "cylinder")
SUBSETS = ("bc", "geo", "prop")


def _extract(archive: Path, root: Path, problem: str, subsets: list[str]) -> None:
    """Accept only CFDBench members and publish complete files atomically."""
    extracted = set()
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            match = re.fullmatch(
                r"(?:(bc|geo|prop)/)?(case[0-9]+)/(case\.json|[uv]\.npy)", member.filename
            )
            if not match:
                continue
            subset, case, name = match.groups()
            # Cylinder archives begin with caseXXXX/, others with subset/caseXXXX/.
            if problem == "cylinder":
                subset = archive.stem
            if subset not in subsets:
                continue
            target = root / problem / subset / case / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with TemporaryDirectory(dir=target.parent) as temp:
                    path = Path(temp) / name
                    with bundle.open(member) as source, path.open("wb") as out:
                        shutil.copyfileobj(source, out)
                    path.replace(target)
            extracted.add(subset)
    expected = {archive.stem} if problem == "cylinder" else set(subsets)
    if missing := expected - extracted:
        raise ValueError(f"Missing CFDBench subsets in {archive}: {sorted(missing)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", nargs="+", choices=PROBLEMS, required=True)
    parser.add_argument("--subset", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--output", type=Path, default=Path("data/cfdbench"))
    args = parser.parse_args(argv)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        parser.error("Install the data dependencies with python -m pip install -e '.[data]'")

    # Only cylinder has one archive per subset on the Hub.
    archives = {}
    for problem in args.problem:
        if problem == "cylinder":
            for subset in args.subset:
                archives[f"cylinder/{subset}.zip"] = problem
        else:
            archives[f"{problem}.zip"] = problem
    folder = snapshot_download(
        repo_id="chen-yingfa/CFDBench",
        repo_type="dataset",
        local_dir=args.output / ".archives",
        allow_patterns=list(archives),
    )
    for filename, problem in archives.items():
        print(f"Extracting {filename} into {args.output / problem}")
        _extract(Path(folder) / filename, args.output, problem, args.subset)


if __name__ == "__main__":
    main()
