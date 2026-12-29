"""Reproduce the numerical and estimation studies using an installed wheel.

Run with python -I /path/to/source/dev_scripts/reproduce_study.py OUTPUT.
The source distribution supplies the study drivers. The installed distribution
must supply all runtime files, with contents identical to those in the source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib import metadata
from pathlib import Path

import pearson_py as pp

ROOT = Path(__file__).resolve().parents[1]


def check_runtime(source: Path, package: Path) -> dict[str, str]:
    """Reject source imports, missing files, changed bytes and unexpected Python modules."""
    if package.resolve().is_relative_to(source.resolve()):
        raise ValueError("Run outside the source tree with a non-editable installation")
    policy = json.loads((source / "PUBLIC_SOURCE_FILES.json").read_bytes())
    expected = {
        name.removeprefix("pearson_py/")
        for name in policy["sources"]
        if name.startswith("pearson_py/")
        and not name.startswith(("pearson_py/tests/", "pearson_py/docs/"))
    }
    actual = {p.relative_to(package).as_posix() for p in package.rglob("*.py")}
    if not expected or actual != {name for name in expected if name.endswith(".py")}:
        raise ValueError("Installed Python module inventory differs from the source distribution")
    hashes = {}
    for name in sorted(expected):
        path = package / name
        if not path.is_file() or not path.resolve().is_relative_to(package.resolve()):
            raise ValueError(f"Missing or external runtime file: {name}")
        data = path.read_bytes()
        if data != (source / "pearson_py" / name).read_bytes():
            raise ValueError(f"Installed runtime differs from source: {name}")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def save(output: Path, name: str, report: dict) -> str:
    data = (json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    (output / name).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the study records")
    args = parser.parse_args()
    package = Path(pp.__file__).resolve().parent
    hashes = check_runtime(ROOT, package)
    installed = metadata.distribution("pearson-py")
    if (
        installed.version != pp.__version__
        or installed.locate_file("pearson_py").resolve() != package
    ):
        raise ValueError("Imported runtime and installation metadata disagree")

    # The wheel deliberately omits tests. Append the companion tree only after
    # validating the complete installed runtime. Its modules keep precedence.
    pp.__path__.append(str(ROOT / "pearson_py"))
    from pearson_py.tests import estimator_validation, public_reference_validation

    args.output.mkdir(parents=True, exist_ok=False)
    reference = public_reference_validation.build_report()
    reference_hash = save(args.output, "public-reference.json", reference)
    study = estimator_validation.run()
    study_hash = save(args.output, "estimation.json", study)
    ok = reference["status"] == "passed" and study["unexpected"] == 0
    result = {
        "status": "passed" if ok else "failed",
        "version": pp.__version__,
        "installed_sha256": hashes,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference_sha256": reference_hash,
        "estimation_sha256": study_hash,
        "cases": reference["case_count"],
        "attempts": len(study["records"]),
        "unexpected": study["unexpected"],
    }
    save(args.output, "reproduction.json", result)
    print(
        f"{result['status']}: {result['cases']} cases and {result['attempts']} estimation attempts"
    )
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
