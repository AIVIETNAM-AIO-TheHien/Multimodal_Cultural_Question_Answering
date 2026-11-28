"""Relay live worker output and preserve journals across the logging-only update."""
import json
import subprocess

from .artifacts import fingerprint

# Match both source snapshots so future inference changes cannot inherit this alias.
_COMPATIBLE_SOURCES = {
    "fe330694709d0a5ae69e50ea06880b4dcf13e9ae304555a591b6b7d0a1912c25": {
        "source_sha": "37444a0998cfb5a2c62f860e54119f6aa57295d4dea9fee7015bb84b192390f4",
        "code_revision": "d48da667d2090c9b123fb205bf4e25fe57ed06cb",
    }
}


def resume_identity(results, identity):
    previous_source = _COMPATIBLE_SOURCES.get(identity["source_sha"])
    if previous_source is None:
        return identity
    runs = results / "runs"
    if (runs / fingerprint(identity) / "predictions.jsonl").is_file():
        return identity
    prior = {**identity, **previous_source}
    directory = runs / fingerprint(prior)
    manifest = directory / "manifest.json"
    if ((directory / "predictions.jsonl").is_file() and manifest.is_file()
            and json.loads(manifest.read_text(encoding="utf-8")) == prior):
        return prior
    return identity


def run_worker(command, env):
    with subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            return process.wait()
        except BaseException:
            process.kill()
            raise
