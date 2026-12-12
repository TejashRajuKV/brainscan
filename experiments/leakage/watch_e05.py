"""Show numbered E05 progress as the training log grows."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import time


def watch(log: Path, total: int, *, once: bool) -> None:
    completed = set()
    for receipt in (log.parent / "metrics").glob("*.json"):
        prediction = log.parent / "predictions" / f"{receipt.stem}.csv"
        try:
            data = json.loads(receipt.read_text(encoding="utf-8"))
            digest = hashlib.sha256(prediction.read_bytes()).hexdigest()
        except (OSError, ValueError):
            continue
        if data.get("run_id") == receipt.stem and data.get("predictions_sha256") == digest:
            completed.add(receipt.stem)
    current = ""

    def update(line: str) -> None:
        nonlocal current
        finished = re.search(
            r"^(?:Skipping completed run |Reusing verified grouped run )(\w+)"
            r"|^\[(\w+)\] Test acc=",
            line,
        )
        if finished:
            run = finished.group(1) or finished.group(2)
            completed.add(run)
            if current.startswith(f"{run} |"):
                current = ""
        epoch = re.match(r"^\[(\w+)\] (Epoch \d+/\d+)", line)
        if epoch and epoch.group(1) not in completed:
            current = f"{epoch.group(1)} | {epoch.group(2)}"

    def status() -> str:
        count = f"{len(completed)}/{total} complete | {max(0, total - len(completed))} remaining"
        if current:
            return f"Run {len(completed) + 1}/{total} | {current} | {count}"
        return count

    with log.open(encoding="utf-8", errors="replace") as stream:
        last_status = ""
        while True:
            offset = stream.tell()
            line = stream.readline()
            if line.endswith("\n"):
                update(line)
                continue
            stream.seek(offset)
            next_status = status()
            if next_status != last_status:
                print(next_status, flush=True)
                last_status = next_status
            if once or len(completed) >= total:
                return
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, default=Path("data/raw/e05-local/full-batch.log"))
    parser.add_argument("--total", type=int, default=39)
    parser.add_argument("--once", action="store_true", help="Print the current status and exit.")
    args = parser.parse_args()
    watch(args.log, args.total, once=args.once)
