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
