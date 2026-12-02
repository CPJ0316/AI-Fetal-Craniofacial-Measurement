from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

CODE_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = CODE_DIR / "notebooks" / "pipeline"


def resolve_config_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()

    current_directory_path = (Path.cwd() / path).resolve()
    if current_directory_path.is_file():
        return current_directory_path
    return (CODE_DIR / path).resolve()


def resolve_user_path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def execute_notebooks(
    flow: str,
    notebook_names: Iterable[str],
    config_path: str,
    mode: int,
    executed_dir: str = "executed",
    kernel_name: str | None = None,
    environment: Mapping[str, str | None] | None = None,
) -> Path:
    """Execute a pipeline in order and save outputs without modifying sources."""
    try:
        import papermill as pm
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Papermill is required. Install the project requirements with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    config = resolve_config_path(config_path)
    if not config.is_file():
        raise FileNotFoundError(f"Pipeline config does not exist: {config}")
    if mode not in (1, 2, 3):
        raise ValueError(f"Unsupported pipeline mode: {mode}")

    sources = [NOTEBOOK_DIR / name for name in notebook_names]
    missing_notebooks = [str(path) for path in sources if not path.is_file()]
    if missing_notebooks:
        raise FileNotFoundError("Pipeline notebooks not found: " + ", ".join(missing_notebooks))

    output_root = Path(executed_dir).expanduser()
    if not output_root.is_absolute():
        output_root = CODE_DIR / output_root
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = output_root.resolve() / flow / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    requested_environment = {
        "PIPELINE_CONFIG": str(config),
        "PIPELINE_MODE": str(mode),
        "PIPELINE_INPUT_DIR": None,
        "PIPELINE_OUTPUT_DIR": None,
    }
    if environment:
        requested_environment.update(environment)

    previous_environment = {
        key: os.environ.get(key) for key in requested_environment
    }
    try:
        for key, value in requested_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

        for source in sources:
            destination = run_dir / source.name
            print(f"\n[{flow}] Executing {source.name}", flush=True)
            kwargs = {"cwd": str(CODE_DIR)}
            if kernel_name:
                kwargs["kernel_name"] = kernel_name
            pm.execute_notebook(str(source), str(destination), **kwargs)
    finally:
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    print(f"\n[{flow}] Executed notebooks saved to: {run_dir}")
    return run_dir