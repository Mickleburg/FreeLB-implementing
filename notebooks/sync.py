"""Update the notebook's source cells after changing the Python implementation."""

import ast
import json
from pathlib import Path


def sync_notebook(root: Path) -> Path:
    path = root / "notebooks/FreeLB_Kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    config = (root / "configs/kaggle_bert_sst2.json").read_text(encoding="utf-8")
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("%%writefile src/freelb/"):
            command = source.split("\n", 1)[0]
            filename = command.removeprefix("%%writefile ")
            target = (root / filename).resolve()
            if target.parent != (root / "src/freelb").resolve():
                raise ValueError(f"Unexpected source path: {filename}")
            source = command + "\n" + target.read_text(encoding="utf-8")
        elif cell["id"] == "parameters":
            assignment = next(
                node
                for node in ast.parse(source).body
                if isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "CONFIG_VALUES"
            )
            lines = source.splitlines(keepends=True)
            lines[assignment.lineno - 1 : assignment.end_lineno] = [
                "CONFIG_VALUES = json.loads(r'''\n" + config.rstrip() + "''')\n"
            ]
            source = "".join(lines)
        cell["source"] = source.splitlines(keepends=True)
        cell["execution_count"] = None
        cell["outputs"] = []
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(sync_notebook(Path(__file__).resolve().parents[1]))
