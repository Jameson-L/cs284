import hashlib
import json
import os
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
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def run_logged(command: list[str], log: Path):
    """Write subprocess output to a log and include its tail on failure."""
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    with log.open("a", encoding="utf-8") as out:
        out.write(f"\n{datetime.now(timezone.utc).isoformat()} {command!r}\n")
        out.flush()
        print("Running:", " ".join(command), flush=True)
        try:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, env=env, check=True)
        except subprocess.CalledProcessError as exc:
            tail = log.read_text(encoding="utf-8", errors="replace")[-6000:]
            raise RuntimeError(f"Command failed; see {log}\n{tail}") from exc


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
