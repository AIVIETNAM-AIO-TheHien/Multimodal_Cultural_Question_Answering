"""Pinned isolated worker environments for models with distinct runtime requirements."""
import json
import os
import subprocess
import sys
from pathlib import Path

from .artifacts import atomic_write, fingerprint

PHI4MM_ENV_NAME = "phi4mm"

WORKER_ENVS = {
    PHI4MM_ENV_NAME: {
        "packages": (
            "transformers==4.48.2",
            "accelerate==1.3.0",
            "peft==0.13.2",
            "backoff==2.2.1",
            "scipy==1.15.1",
            "einops==0.8.0",
            "soundfile==0.13.1",
            "huggingface-hub==0.28.1",
            "tokenizers==0.21.1",
        ),
        "provenance_packages": (
            "torch",
            "torchvision",
            "transformers",
            "accelerate",
            "peft",
            "backoff",
            "scipy",
            "einops",
            "soundfile",
            "huggingface-hub",
            "tokenizers",
            "Pillow",
        ),
        "required_versions": {
            "transformers": "4.48.2",
            "accelerate": "1.3.0",
            "peft": "0.13.2",
            "backoff": "2.2.1",
            "scipy": "1.15.1",
            "einops": "0.8.0",
            "soundfile": "0.13.1",
            "huggingface-hub": "0.28.1",
            "tokenizers": "0.21.1",
        },
    },
}

_PROBE_SCRIPT = (
    "import json, sys; from importlib.metadata import PackageNotFoundError, version; "
    "names = json.loads(sys.argv[1]); "
    "result = {}; "
    "\nfor name in names:\n"
    "    try:\n"
    "        result[name] = version(name)\n"
    "    except PackageNotFoundError:\n"
    "        result[name] = 'missing'\n"
    "print(json.dumps(result, sort_keys=True))"
)


def _venv_python(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts/python.exe"
    return environment / "bin/python"


def worker_env_spec(name: str) -> dict:
    if name not in WORKER_ENVS:
        raise ValueError(f"Unknown worker environment: {name}")
    return WORKER_ENVS[name]


def worker_env_fingerprint(name: str) -> str:
    spec = worker_env_spec(name)
    return fingerprint({"name": name, "packages": list(spec["packages"])})


def inspect_worker_packages(python: Path, name: str) -> dict[str, str]:
    spec = worker_env_spec(name)
    output = subprocess.check_output(
        [str(python), "-c", _PROBE_SCRIPT, json.dumps(list(spec["provenance_packages"]))],
        text=True,
    )
    data = json.loads(output)
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected package provenance output from worker {name}")
    return {str(key): str(value) for key, value in data.items()}


def verify_worker_packages(packages: dict[str, str], name: str) -> dict[str, str]:
    spec = worker_env_spec(name)
    mismatches = [
        f"{pkg}=={expected} (got {packages.get(pkg, 'missing')})"
        for pkg, expected in spec["required_versions"].items()
        if packages.get(pkg) != expected
    ]
    if mismatches:
        raise RuntimeError(
            f"Worker environment {name!r} does not match pinned requirements: "
            + ", ".join(mismatches)
        )
    return packages


def setup_worker_env(name: str, environment: Path, *, base_python: str | Path | None = None) -> Path:
    """Create or verify an isolated worker venv inheriting CUDA torch/torchvision."""
    spec = worker_env_spec(name)
    stamp_value = worker_env_fingerprint(name)
    executable = _venv_python(environment)
    stamp = environment / f".mmcqa-worker-{name}"
    if executable.exists() and stamp.exists() and stamp.read_text(encoding="utf-8") == stamp_value:
        verify_worker_packages(inspect_worker_packages(executable, name), name)
        return executable
    python_spec = str(base_python) if base_python is not None else sys.executable
    subprocess.run(
        ["uv", "venv", "--allow-existing", "--system-site-packages",
         "--python", python_spec, str(environment)],
        check=True,
    )
    requirements = environment / f"requirements-{name}.txt"
    atomic_write(requirements, "\n".join(spec["packages"]) + "\n")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(executable), "-r", str(requirements)],
        check=True,
    )
    verify_worker_packages(inspect_worker_packages(executable, name), name)
    atomic_write(stamp, stamp_value)
    return executable
