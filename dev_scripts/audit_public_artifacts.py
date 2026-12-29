"""Check wheel/sdist against the source inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path

try:
    from .source_inventory import source_paths
except ImportError:  # Executing this file directly from an installed source tree.
    from source_inventory import source_paths

ROOT = Path(__file__).resolve().parents[1]
METADATA_FILES = {
    "PKG-INFO",
    "setup.cfg",
    "pearson_py.egg-info/PKG-INFO",
    "pearson_py.egg-info/SOURCES.txt",
    "pearson_py.egg-info/dependency_links.txt",
    "pearson_py.egg-info/requires.txt",
    "pearson_py.egg-info/top_level.txt",
}


def require(condition, message: str) -> None:
    """Keep data-boundary enforcement active even under python -O."""
    if not condition:
        raise ValueError(message)


def audit(path: Path, root: Path = ROOT) -> dict:
    sources = {item.as_posix() for item in source_paths(root)}
    expected_runtime = {
        p
        for p in sources
        if p.startswith("pearson_py/")
        and not p.startswith(("pearson_py/tests/", "pearson_py/docs/"))
    }
    inspected = 0
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            require(
                len(archive.namelist()) == len(set(archive.namelist())), "duplicate wheel member"
            )
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                if name in expected_runtime:
                    require(
                        archive.read(name) == (root / name).read_bytes(),
                        f"source bytes changed: {name}",
                    )
                else:
                    prefix, separator, metadata = name.partition(".dist-info/")
                    allowed_metadata = {
                        "LICENSE",
                        "licenses/LICENSE",
                        "METADATA",
                        "WHEEL",
                        "RECORD",
                        "top_level.txt",
                    }
                    require(
                        separator
                        and prefix.startswith("pearson_py-")
                        and metadata in allowed_metadata,
                        f"unapproved wheel member: {name}",
                    )
                inspected += 1
            require(
                expected_runtime <= set(archive.namelist()), "runtime source missing from wheel"
            )
    else:
        with tarfile.open(path) as archive:
            members = {}
            prefix = path.name.removesuffix(".tar.gz")
            for member in archive.getmembers():
                require(
                    member.name == prefix or member.name.startswith(prefix + "/"),
                    f"invalid source archive root: {member.name}",
                )
                if member.isdir():
                    require(".." not in Path(member.name).parts, "invalid source directory")
                    continue
                require(member.isfile(), f"nonregular archive member: {member.name}")
                _, separator, name = member.name.partition("/")
                require(name not in members, f"duplicate sdist member: {name}")
                require(
                    separator and name in sources | METADATA_FILES,
                    f"unapproved sdist member: {name}",
                )
                data = archive.extractfile(member).read()
                if name in sources:
                    require(data == (root / name).read_bytes(), f"source bytes changed: {name}")
                if name.endswith("SOURCES.txt"):
                    listed = set(data.decode().splitlines())
                    require(
                        listed <= sources | METADATA_FILES, "sdist metadata lists unapproved paths"
                    )
                members[name] = member
                inspected += 1
            require(
                sources <= set(members),
                f"public source missing from sdist: {sorted(sources - set(members))}",
            )
    return {
        "artifact": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "members_checked": inspected,
        "status": "passed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([audit(path) for path in args.artifacts], indent=2))


if __name__ == "__main__":
    main()
