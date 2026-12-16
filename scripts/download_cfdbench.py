"""Download selected interpolated CFDBench archives and unpack only requested cases."""

from __future__ import annotations

import argparse
import re
import shutil
import stat
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
from zlib import crc32

PROBLEMS = ("cavity", "tube", "dam", "cylinder")
SUBSETS = ("bc", "geo", "prop")
CASE_FILES = {"case.json", "u.npy", "v.npy"}


def _matches(path: Path, member: ZipInfo) -> bool:
    """Avoid mixing a retained file from another release with a new case."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size != member.file_size:
        return False
    checksum = 0
    with path.open("rb") as existing:
        while chunk := existing.read(1 << 20):
            checksum = crc32(chunk, checksum)
    return checksum == member.CRC


def _extract(archive: Path, root: Path, problem: str, subsets: list[str]) -> None:
    """Validate complete cases before extracting. Ignore images and unknown members."""
    root = root.resolve()
    expected = {archive.stem} if problem == "cylinder" else set(subsets)
    if problem not in PROBLEMS or not expected <= set(subsets) <= set(SUBSETS):
        raise ValueError("Unexpected problem or subset")
    cases: dict[Path, dict[str, ZipInfo]] = {}
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            match = re.fullmatch(
                r"(?:(bc|geo|prop)/)?(case[0-9]+)/(case\.json|[uv]\.npy)",
                member.filename.removeprefix(f"{problem}/"),
            )
            if not match:
                continue
            subset, case, name = match.groups()
            # Cylinder has an archive per split, the other ZIPs contain split folders.
            if problem == "cylinder" and subset is None:
                subset = archive.stem
            if subset not in expected:
                continue
            files = cases.setdefault(root / problem / subset / case, {})
            if name in files or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Duplicate or symlinked member in {archive}: {member.filename}")
            files[name] = member
        if missing := expected - {path.parent.name for path in cases}:
            raise ValueError(f"Missing CFDBench subsets in {archive}: {sorted(missing)}")
        for path, files in cases.items():
            if path.resolve() != path or files.keys() != CASE_FILES:
                raise ValueError(f"Unsafe or incomplete case in {archive}: {path}")
        for path, files in cases.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temp:
                staged = Path(temp) / path.name
                staged.mkdir()
                for name, member in files.items():
                    target = path / name
                    if target.exists() or target.is_symlink():
                        if not _matches(target, member):
                            raise FileExistsError(f"Conflicting CFDBench file: {target}")
                        continue
                    with bundle.open(member) as source, (staged / name).open("wb") as out:
                        shutil.copyfileobj(source, out, 1 << 20)
                # CRC failures while reading cannot publish a partial new case.
                if not path.exists():
                    staged.rename(path)
                else:
                    for file in staged.iterdir():
                        file.replace(path / file.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", nargs="+", choices=PROBLEMS, required=True)
    parser.add_argument("--subset", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--output", type=Path, default=Path("data/cfdbench"))
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Cache downloaded ZIPs in OUTPUT/.archives for reuse on later runs",
    )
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
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / ".archives"
    if args.keep_zip and cache.resolve() != args.output.resolve() / ".archives":
        parser.error(f"Refusing redirected archive directory: {cache}")
    # Default to a private temporary directory. Never remove a previously
    # retained archive or the user's shared Hugging Face cache.
    location = nullcontext(cache) if args.keep_zip else TemporaryDirectory(dir=args.output)
    with location as local_dir:
        folder = snapshot_download(
            repo_id="chen-yingfa/CFDBench",
            repo_type="dataset",
            local_dir=Path(local_dir),
            allow_patterns=list(archives),
        )
        for filename, problem in archives.items():
            print(f"Extracting {filename} into {args.output / problem}")
            _extract(Path(folder) / filename, args.output, problem, args.subset)


if __name__ == "__main__":
    main()
