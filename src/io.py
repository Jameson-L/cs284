import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def write_json(path: Path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def run(command: list[str], log: Path):
    """No shell interpolation; preserve full external-program logs on failures."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as out:
        out.write(f"\n{datetime.now(timezone.utc).isoformat()} {command!r}\n")
        out.flush()
        print("Running:", " ".join(command), flush=True)
        try:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Command failed; see {log}\n{log.read_text()[-6000:]}") from exc


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_manifest_path(run_dir, value):
    """Read run-relative paths and older manifests written relative to the cwd."""
    path = Path(value)
    candidates = [path] if path.is_absolute() else [Path(run_dir)/path, path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Source run path does not exist: {value}")
