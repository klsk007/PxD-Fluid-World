"""Download selected interpolated CFDBench archives and unpack only requested cases."""

from __future__ import annotations

import argparse
import io
import re
import shutil
import stat
import sys
import time
from contextlib import nullcontext
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZipInfo
from zlib import crc32

PROBLEMS = ("cavity", "tube", "dam", "cylinder")
SUBSETS = ("bc", "geo", "prop")
CASE_FILES = {"case.json", "u.npy", "v.npy"}
HUB = "https://huggingface.co/datasets/chen-yingfa/CFDBench/resolve/main/"


class HTTPRangeFile(io.RawIOBase):
    """Seekable ZIP/ZIP64 input with one in-memory range and no archive cache.

    Fetch the directory tail first. ZipFile then seeks directly to requested
    members and checks their CRCs during extraction. Reject full responses and
    changed representations to avoid mixing different versions of an archive.
    """

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.position = 0
        self._fetch(-131072)

    def _fetch(self, start: int, end: int | None = None):
        for attempt in range(4):
            try:
                self._fetch_once(start, end)
                return
            except (URLError, IncompleteRead, ConnectionError) as error:
                if isinstance(error, HTTPError) and error.code not in (
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                ):
                    raise
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    def _fetch_once(self, start: int, end: int | None):
        span = str(start) if end is None else f"{start}-{end - 1}"
        request = Request(
            self.url, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"}
        )
        with urlopen(request) as response:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if response.status != 206 or not match:
                raise OSError("Server did not honor HTTP Range; use a full ZIP download")
            first, last, size = map(int, match.groups())
            etag = response.headers.get("ETag")
            if end is None:
                self.size, self.etag = size, etag
                start, end = max(0, size + start), size
            if (first, last + 1, size, etag) != (start, end, self.size, self.etag):
                raise OSError("Inconsistent HTTP range or changed remote archive")
            self.cache = response.read(end - start + 1)
            if len(self.cache) != end - start:
                raise OSError("Incomplete HTTP range")
            self.first = start

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid whence")
        position = (0, self.position, self.size)[whence] + offset
        if position < 0:
            raise OSError("Cannot seek before start of archive")
        self.position = position
        return position

    def prefetch(self, start, end):
        """Combine contiguous members into one request, bounded to 128 MiB."""
        if not (self.first <= start and end <= self.first + len(self.cache)):
            self._fetch(start, min(self.size, end, start + (128 << 20)))

    def read(self, size=-1):
        start = self.position
        end = min(self.size, start + size) if size >= 0 else self.size
        if end <= start:
            return b""
        if not (self.first <= start and end <= self.first + len(self.cache)):
            self._fetch(start, min(self.size, max(end, start + (8 << 20))))
        self.position = end
        return self.cache[start - self.first : end - self.first]


def _matches(path: Path, member: ZipInfo) -> bool:
    """Avoid mixing a retained file from another release with a new case."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size != member.file_size:
        return False
    checksum = 0
    with path.open("rb") as existing:
        while chunk := existing.read(1 << 20):
            checksum = crc32(chunk, checksum)
    return checksum == member.CRC


def _extract(
    archive: Path,
    root: Path,
    problem: str,
    subsets: list[str],
    selected: set[str] | None = None,
    source: HTTPRangeFile | None = None,
) -> None:
    """Validate complete cases before extracting. Ignore images and unknown members."""
    root = root.resolve()
    expected = {archive.stem} if problem == "cylinder" else set(subsets)
    if problem not in PROBLEMS or not expected <= set(subsets) <= set(SUBSETS):
        raise ValueError("Unexpected problem or subset")
    cases: dict[Path, dict[str, ZipInfo]] = {}
    with ZipFile(source if source is not None else archive) as bundle:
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
            if selected is not None and f"{problem}/{subset}/{case}" not in selected:
                continue
            files = cases.setdefault(root / problem / subset / case, {})
            if name in files or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Duplicate or symlinked member in {archive}: {member.filename}")
            files[name] = member
        if selected is not None:
            if missing := selected - {path.relative_to(root).as_posix() for path in cases}:
                raise ValueError(f"Missing requested cases in {archive}: {sorted(missing)}")
        elif missing := expected - {path.parent.name for path in cases}:
            raise ValueError(f"Missing CFDBench subsets in {archive}: {sorted(missing)}")
        for path, files in cases.items():
            if path.resolve() != path or files.keys() != CASE_FILES:
                raise ValueError(f"Unsafe or incomplete case in {archive}: {path}")
        for path, files in cases.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temp:
                staged = Path(temp) / path.name
                staged.mkdir()
                if source is not None:
                    pending = [m for name, m in files.items() if not (path / name).exists()]
                    if pending:
                        # Include space for local member headers and ZIP64 extras.
                        source.prefetch(
                            min(m.header_offset for m in pending),
                            max(m.header_offset + m.compress_size for m in pending) + 4096,
                        )
                for name, member in files.items():
                    target = path / name
                    if target.exists() or target.is_symlink():
                        if not _matches(target, member):
                            raise FileExistsError(f"Conflicting CFDBench file: {target}")
                        continue
                    with bundle.open(member) as stream, (staged / name).open("wb") as out:
                        shutil.copyfileobj(stream, out, 1 << 20)
                # CRC failures while reading cannot publish a partial new case.
                if not path.exists():
                    staged.rename(path)
                else:
                    for file in staged.iterdir():
                        file.replace(path / file.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", nargs="+", choices=PROBLEMS)
    parser.add_argument("--subset", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--output", type=Path, default=Path("data/cfdbench"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--v030", action="store_true", help="Range-download only the v0.3 benchmark cases"
    )
    selection.add_argument(
        "--cases", nargs="+", help="Range-download paths such as cylinder/prop/case0072"
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Cache downloaded ZIPs in OUTPUT/.archives for reuse on later runs",
    )
    args = parser.parse_args(argv)
    if args.v030 or args.cases:
        if args.keep_zip:
            parser.error("--keep-zip requires a full ZIP download")
        if args.v030:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
            from splits_v030 import case_paths

            args.cases = [case for _, case in case_paths()]
        requests: dict[tuple[str, str], set[str]] = {}
        for case in args.cases:
            if not re.fullmatch(r"(cavity|tube|dam|cylinder)/(bc|geo|prop)/case[0-9]+", case):
                parser.error(f"Expected problem/subset/caseXXXX: {case}")
            problem, subset, _ = case.split("/")
            if problem in (args.problem or PROBLEMS) and subset in args.subset:
                name = f"cylinder/{subset}.zip" if problem == "cylinder" else f"{problem}.zip"
                requests.setdefault((problem, name), set()).add(case)
        if not requests:
            parser.error("No cases selected")
        for (problem, name), cases in requests.items():
            print(f"Reading {len(cases)} cases from {name}")
            with HTTPRangeFile(HUB + name) as source:
                _extract(Path(name), args.output, problem, args.subset, cases, source)
        return
    if not args.problem:
        parser.error("Select --problem, --v030, or --cases")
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
