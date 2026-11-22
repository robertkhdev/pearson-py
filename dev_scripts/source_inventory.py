"""Check source inventory, sdist manifest, and Git tree membership."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path, PurePosixPath

POLICY_NAME = "PUBLIC_SOURCE_FILES.json"


def source_paths(root: Path) -> list[Path]:
    """Read exactly the reviewed file list; a missing required file is an error."""
    policy = json.loads((root / POLICY_NAME).read_text())
    names = policy["sources"]
    if len(names) != len(set(names)):
        raise ValueError("duplicate public source path")
    selected = []
    for name in sorted(names):
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or name != path.as_posix()
            or any(c in name for c in "*?[]")
            or ".." in path.parts
            or "\\" in name
            or any(c.isspace() for c in name)
        ):
            raise ValueError(f"invalid public source path: {name}")
        if ".git" in path.parts or any(part.startswith(".env") for part in path.parts):
            raise ValueError(f"invalid metadata path in source inventory: {name}")
        original = root / Path(name)
        if any((root / Path(*path.parts[:i])).is_symlink() for i in range(1, len(path.parts) + 1)):
            raise ValueError(f"public export rejects symlink/outside source: {name}")
        if not original.is_file():
            raise FileNotFoundError(f"required public source file is missing: {name}")
        if not original.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"public export rejects outside source: {name}")
        if path.suffix == ".ipynb":
            notebook = json.loads(original.read_text())
            if any(cell.get("outputs") or cell.get("attachments") for cell in notebook["cells"]):
                raise ValueError(
                    f"public notebook must not contain saved outputs/attachments: {name}"
                )
        selected.append(Path(name))
    return selected


def manifest_text(paths: list[Path]) -> str:
    """Reset setuptools' automatic file discovery before exact public includes."""
    lines = [
        "# Generated from PUBLIC_SOURCE_FILES.json by source_inventory.py.",
        "global-exclude *",
    ]
    lines.extend(f"include {path.as_posix()}" for path in paths)
    return "\n".join(lines) + "\n"


def check_manifest(root: Path, paths: list[Path]) -> None:
    if (root / "MANIFEST.in").read_text() != manifest_text(paths):
        raise ValueError("MANIFEST.in differs from reviewed public policy; run --write-manifest")


def check_public_tree(root: Path, paths: list[Path], *, initial_candidate: bool = False) -> None:
    """Verify what Git will distribute, including the initial release's ancestry."""

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)

    tree = git("ls-tree", "-r", "-z", "HEAD").split(b"\0")
    tracked = set()
    for entry in filter(None, tree):
        metadata, name = entry.split(b"\t", 1)
        mode, kind, _ = metadata.split()
        if mode not in {b"100644", b"100755"} or kind != b"blob":
            raise ValueError(f"public Git tree contains a nonregular file: {name!r}")
        tracked.add(name.decode("utf-8"))
    approved = {path.as_posix() for path in paths}
    if tracked != approved:
        raise ValueError(
            f"Git tree differs from public inventory: extra={sorted(tracked - approved)}, "
            f"missing={sorted(approved - tracked)}"
        )
    if git("diff", "--name-only", "HEAD", "--"):
        raise ValueError("tracked working files differ from the public commit")
    if initial_candidate:
        # Read the actual commit object: shallow clones can hide parent history
        # from rev-list even though publishing that commit requires its ancestors.
        headers = git("cat-file", "-p", "HEAD").split(b"\n\n", 1)[0].splitlines()
        if any(line.startswith(b"parent ") for line in headers):
            raise ValueError("initial public candidate must be a root commit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-manifest", action="store_true")
    group.add_argument("--check-git", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = source_paths(root)
    if args.write_manifest:
        (root / "MANIFEST.in").write_text(manifest_text(paths))
    else:
        check_manifest(root, paths)
        if args.check_git:
            check_public_tree(root, paths)
    print(f"Source inventory verified: {len(paths)} files")


if __name__ == "__main__":
    main()
