import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_rgb(path: Path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_image(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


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
