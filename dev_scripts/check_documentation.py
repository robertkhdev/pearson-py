"""Execute maintained Markdown recipes, example scripts, and notebook cells.

Code fences run in a fresh namespace per fence, so each recipe is self-contained.
Notebook cells execute in order in one namespace. No saved notebook outputs are
written. Run this in the installed source environment with the examples extra.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-notebook", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    paths = [ROOT / "README.md", ROOT / "MIGRATION.md", *sorted((ROOT / "docs").glob("*.md"))]
    # Resolve documentation links against the shipped source inventory.
    policy = json.loads((ROOT / "PUBLIC_SOURCE_FILES.json").read_text())
    public_paths = {(ROOT / name).resolve() for name in policy["sources"]}

    def check_links(path, text):
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = target.strip("<>").split("#", 1)[0]
            if target and not target.startswith(("https:", "http:", "mailto:")):
                destination = (path.parent / target).resolve()
                if destination not in public_paths or not destination.is_file():
                    raise AssertionError(f"link target is not a public source: {path}: {target}")

    for name in policy["sources"]:
        path = ROOT / name
        if name.endswith(".md"):
            check_links(path, path.read_text())
        elif name.endswith(".ipynb"):
            for cell in json.loads(path.read_text())["cells"]:
                if cell["cell_type"] == "markdown":
                    check_links(path, "".join(cell["source"]))
    executed = 0
    with contextlib.redirect_stdout(io.StringIO()):
        for path in paths:
            for index, match in enumerate(
                re.finditer(r"```python\s*\n(.*?)```", path.read_text(), re.S)
            ):
                code = compile(match.group(1), f"{path}:{index + 1}", "exec")
                exec(code, {"__name__": "__documentation_check__"})
                executed += 1
        for name in ["demo_pearson.py", "complete_demo.py"]:
            runpy.run_path(str(ROOT / "docs" / "examples" / name), run_name="__main__")
        if not args.skip_notebook:
            import matplotlib.pyplot as plt

            notebook = ROOT / "docs" / "examples" / "quickstart_guide.ipynb"
            contents = json.loads(notebook.read_text())
            namespace = {"__name__": "__notebook_check__"}
            for index, cell in enumerate(contents["cells"]):
                if cell["cell_type"] == "code":
                    source = "".join(cell["source"])
                    if source.lstrip().startswith(("%", "!")):
                        raise AssertionError("maintained notebook must not require IPython magics")
                    exec(compile(source, f"{notebook}:cell{index}", "exec"), namespace)
            plt.close("all")
    print(
        f"documentation smoke passed: {executed} Python fences, 2 scripts, notebook={not args.skip_notebook}"
    )


if __name__ == "__main__":
    main()
