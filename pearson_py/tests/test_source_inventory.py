"""Verify the packaged source inventory and Git tree checks."""

import json
import subprocess
from pathlib import Path

import pytest

from dev_scripts import source_inventory as snapshot

pytestmark = [pytest.mark.core, pytest.mark.generated]


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def write_policy(root: Path, names: list[str]) -> None:
    policy = {"schema_version": 1, "sources": sorted(names)}
    (root / snapshot.POLICY_NAME).write_text(json.dumps(policy, indent=2) + "\n")
    (root / "MANIFEST.in").write_text(
        snapshot.manifest_text([Path(name) for name in sorted(names)])
    )


def test_git_inventory_and_initial_commit(tmp_path):
    root = tmp_path / "candidate"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Candidate Test")
    git(root, "config", "user.email", "candidate@example.invalid")
    write_policy(root, [snapshot.POLICY_NAME, "MANIFEST.in"])
    paths = snapshot.source_paths(root)
    git(root, "add", ".")
    git(root, "commit", "-qm", "public root")
    snapshot.check_public_tree(root, paths, initial_candidate=True)
    (root / "extra.txt").write_text("synthetic")
    git(root, "add", "extra.txt")
    with pytest.raises(ValueError, match="working files differ"):
        snapshot.check_public_tree(root, paths)
    git(root, "commit", "-qm", "extra file")
    with pytest.raises(ValueError, match=r"extra\.txt"):
        snapshot.check_public_tree(root, paths)
    git(root, "rm", "extra.txt")
    git(root, "commit", "-qm", "remove extra file")
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", root.as_uri(), str(shallow))
    snapshot.check_public_tree(shallow, paths)
    with pytest.raises(ValueError, match="root commit"):
        snapshot.check_public_tree(shallow, paths, initial_candidate=True)


@pytest.mark.parametrize("name", ["../extra.py", "docs/*.md", "docs//examples.py"])
def test_manifest_requires_exact_relative_filenames(tmp_path, name):
    write_policy(tmp_path, [name])
    with pytest.raises(ValueError, match="invalid public source path"):
        snapshot.source_paths(tmp_path)


def test_wheel_rejects_unlisted_modules(tmp_path):
    import zipfile

    from dev_scripts.audit_public_artifacts import audit

    write_policy(tmp_path, [snapshot.POLICY_NAME, "MANIFEST.in"])
    path = tmp_path / "example.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("unused.py", "")
    with pytest.raises(ValueError, match="unapproved wheel member"):
        audit(path, tmp_path)


def test_duplicate_wheel_member_is_rejected(tmp_path):
    import zipfile

    from dev_scripts.audit_public_artifacts import audit

    write_policy(tmp_path, [snapshot.POLICY_NAME, "MANIFEST.in"])
    path = tmp_path / "example.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("pearson_py-1.dist-info/METADATA", "first")
        with pytest.warns(UserWarning, match="Duplicate"):
            archive.writestr("pearson_py-1.dist-info/METADATA", "second")
    with pytest.raises(ValueError, match="duplicate wheel"):
        audit(path, tmp_path)


@pytest.mark.parametrize(
    "member,reason",
    [("example/PKG-INFO", "duplicate sdist"), ("other/PKG-INFO", "invalid source archive root")],
)
def test_ambiguous_source_archive_is_rejected(tmp_path, member, reason):
    import tarfile

    from dev_scripts.audit_public_artifacts import audit

    write_policy(tmp_path, [snapshot.POLICY_NAME, "MANIFEST.in"])
    path = tmp_path / "example.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name in ("example/PKG-INFO", member):
            archive.addfile(tarfile.TarInfo(name))
    with pytest.raises(ValueError, match=reason):
        audit(path, tmp_path)


def test_study_requires_separate_matching_installation(tmp_path):
    from dev_scripts.reproduce_study import check_runtime

    root = tmp_path / "source"
    source = root / "pearson_py"
    installed = tmp_path / "install" / "pearson_py"
    for directory in (source, installed):
        directory.mkdir(parents=True)
        (directory / "__init__.py").write_text("same")
        (directory / "py.typed").touch()
    write_policy(root, ["pearson_py/__init__.py", "pearson_py/py.typed"])
    with pytest.raises(ValueError, match="non-editable"):
        check_runtime(root, source)
    assert set(check_runtime(root, installed)) == {"__init__.py", "py.typed"}
    (installed / "py.typed").unlink()
    with pytest.raises(ValueError, match="Missing"):
        check_runtime(root, installed)
    (installed / "py.typed").touch()
    (installed / "__init__.py").write_text("changed")
    with pytest.raises(ValueError, match="differs from source"):
        check_runtime(root, installed)
    (installed / "extra.py").touch()
    with pytest.raises(ValueError, match="module inventory"):
        check_runtime(root, installed)
