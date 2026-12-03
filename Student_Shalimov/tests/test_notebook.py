import ast
import json
import runpy
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "FreeLB_Kaggle.ipynb"


def test_notebook_contains_current_source_and_no_saved_outputs():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    identifiers = [cell["id"] for cell in notebook["cells"]]
    assert len(identifiers) == len(set(identifiers))
    embedded = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        source = "".join(cell["source"])
        if source.startswith("%%writefile "):
            command, code = source.split("\n", 1)
            relative = command.removeprefix("%%writefile ")
            assert relative.startswith("src/freelb/")
            assert code.rstrip() == (ROOT / relative).read_text(encoding="utf-8").rstrip()
            embedded.add(relative)
            compile(code, relative, "exec")
        else:
            compile(source, cell["id"], "exec")
    assert embedded == {
        path.relative_to(ROOT).as_posix() for path in (ROOT / "src/freelb").glob("*.py")
    }


def test_notebook_uses_cuda_and_regular_checkpoints_without_replacing_torch():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    tree = ast.parse(cells["parameters"])
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "CONFIG_VALUES"
    )
    config = json.loads(ast.literal_eval(assignment.value.args[0]))
    assert config == json.loads((ROOT / "configs/kaggle_bert_sst2.json").read_text())
    assert config["device"] == "cuda"
    assert config["save_every_updates"] == 100
    assert config["eval_every_updates"] == 100
    assert config["batch_size"] * config["gradient_accumulation_steps"] == 32
    assert "system_site_packages=True" in cells["dependencies"]
    assert "torch==" not in cells["dependencies"]


def test_environment_setup_repairs_partial_venv_without_ensurepip(tmp_path, monkeypatch):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join(
        next(cell for cell in notebook["cells"] if cell["id"] == "dependencies")["source"]
    )
    environment = tmp_path / "env"
    source = source.replace('Path("/kaggle/temp/freelb-env")', f"Path({str(environment)!r})")
    calls = []

    def forbidden_ensurepip(*args):
        raise AssertionError("Environment creation must not invoke ensurepip")

    def install(command, **kwargs):
        calls.append(command)
        assert kwargs["check"] is True
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(venv.EnvBuilder, "_setup_pip", forbidden_ensurepip)
    monkeypatch.setattr(subprocess, "run", install)
    namespace = {}
    exec(compile(source, "dependencies", "exec"), namespace)
    assert Path(namespace["TRAIN_PYTHON"]).is_file()
    # Re-running after a failed setup must repair, rather than skip, the environment.
    (environment / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
    exec(compile(source, "dependencies", "exec"), namespace)
    assert "include-system-site-packages = true" in (environment / "pyvenv.cfg").read_text()
    assert len(calls) == 2
    assert calls[0][:5] == [sys.executable, "-m", "pip", "--python", namespace["TRAIN_PYTHON"]]
    assert calls[0][5] == "install"


def test_download_archives_preserve_model_metrics_and_full_checkpoint_parts(tmp_path):
    from zipfile import ZipFile

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join(next(cell for cell in notebook["cells"] if cell["id"] == "download")["source"])
    run = tmp_path / "runs/bert-sst2-freelb"
    (run / "best").mkdir(parents=True)
    (run / "best/config.json").write_text("{}")
    (run / "best/model.safetensors").write_bytes(b"trained model")
    (run / "summary.json").write_text('{"status":"completed"}')
    (run / "last.pt").write_bytes(b"optimizer and weights")
    (tmp_path / "results.csv").write_text("accuracy\n0.9\n")
    original = bytes(range(256)) * 3
    (tmp_path / "freelb-results.zip").write_bytes(original)
    source = source.replace("SPLIT_FULL_ARCHIVE = False", "SPLIT_FULL_ARCHIVE = True")
    source = source.replace("PART_SIZE = 250 * 1024**2", "PART_SIZE = 256")
    # Exercise file creation without requiring the notebook display frontend.
    tree = ast.parse(source)
    tree.body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module == "IPython.display")
    ]
    namespace = {
        "WORK": tmp_path,
        "RUN_DIR": run,
        "display": lambda value: None,
        "FileLink": lambda value: value,
    }
    exec(compile(tree, "download", "exec"), namespace)
    with ZipFile(tmp_path / "freelb-model.zip") as archive:
        assert archive.read("best/model.safetensors") == b"trained model"
        assert archive.read("run/summary.json") == b'{"status":"completed"}'
        assert "results.csv" in archive.namelist()
        assert not any("last.pt" in name for name in archive.namelist())
    parts = sorted((tmp_path / "freelb-download-parts").glob("*.part*"))
    assert len(parts) == 3
    assert b"".join(path.read_bytes() for path in parts) == original
    assert (run / "last.pt").read_bytes() == b"optimizer and weights"


def test_sync_updates_source_and_configuration_after_team_changes(tmp_path):
    for directory in ("notebooks", "src/freelb", "configs"):
        (tmp_path / directory).mkdir(parents=True)
    shutil.copyfile(NOTEBOOK, tmp_path / "notebooks/FreeLB_Kaggle.ipynb")
    for source in (ROOT / "src/freelb").glob("*.py"):
        shutil.copyfile(source, tmp_path / "src/freelb" / source.name)
    implementation = tmp_path / "src/freelb/algorithm.py"
    implementation.write_text(
        implementation.read_text(encoding="utf-8") + "\n# Changed algorithm\n", encoding="utf-8"
    )
    config = json.loads((ROOT / "configs/kaggle_bert_sst2.json").read_text())
    config["seed"] = 123
    (tmp_path / "configs/kaggle_bert_sst2.json").write_text(json.dumps(config))
    sync = runpy.run_path(str(ROOT / "notebooks/sync.py"))["sync_notebook"]
    sync(tmp_path)
    notebook = json.loads((tmp_path / "notebooks/FreeLB_Kaggle.ipynb").read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    assert cells["source-algorithm"].endswith("# Changed algorithm\n")
    tree = ast.parse(cells["parameters"])
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "CONFIG_VALUES"
    )
    assert json.loads(ast.literal_eval(assignment.value.args[0])) == config
