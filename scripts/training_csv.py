"""Split or restore the training CSV without changing quoting or line endings."""
import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "aggregated_train.csv"
PARTS = ROOT / "data" / "aggregated_train"
LIMIT = 40_000_000


def records(path):
    # csv.reader determines record boundaries, including embedded newlines.
    with path.open(encoding="utf-8", newline="") as stream:
        lines = []

        def capture():
            for line in stream:
                lines.append(line)
                yield line

        for row in csv.reader(capture(), strict=True):
            yield "".join(lines).encode(), len(row)
            lines.clear()


def split():
    rows = records(SOURCE)
    header, width = next(rows)
    digest = hashlib.sha256(header)
    parts = []
    with tempfile.TemporaryDirectory(dir=PARTS.parent) as tmp:
        folder = Path(tmp)
        block = bytearray(header)
        count = 0

        def flush():
            name = f"part-{len(parts)+1:03}.csv"
            (folder / name).write_bytes(block)
            parts.append(dict(file=name, rows=count, sha256=hashlib.sha256(block).hexdigest()))

        for raw, fields in rows:
            if fields != width or len(raw) + len(header) > LIMIT:
                raise ValueError("Invalid or oversized CSV record")
            if len(block) + len(raw) > LIMIT:
                flush()
                block = bytearray(header)
                count = 0
            digest.update(raw)
            block.extend(raw)
            count += 1
        flush()
        manifest = dict(sha256=digest.hexdigest(), parts=parts)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        PARTS.mkdir(exist_ok=True)
        for item in folder.iterdir():
            item.replace(PARTS / item.name)
        for old in PARTS.glob("part-[0-9][0-9][0-9].csv"):
            if old.name not in {p["file"] for p in parts}:
                old.unlink()


def restore(check):
    manifest = json.loads((PARTS / "manifest.json").read_text())
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        output = Path(tmp) / SOURCE.name
        with output.open("wb") as out:
            for i, part in enumerate(manifest["parts"]):
                data = (PARTS / part["file"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != part["sha256"]:
                    raise ValueError(part["file"])
                if i:
                    data = data[len(header):]
                else:
                    header = next(records(PARTS / part["file"]))[0]
                digest.update(data)
                out.write(data)
        if digest.hexdigest() != manifest["sha256"]:
            raise ValueError("Combined checksum mismatch")
        if not check:
            if SOURCE.exists():
                import filecmp
                if not filecmp.cmp(output, SOURCE, shallow=False):
                    raise FileExistsError("Move the differing local CSV before restoring")
            else:
                output.replace(SOURCE)
    print(sum(p["rows"] for p in manifest["parts"]), "rows verified", digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["split", "restore", "check"])
    action = parser.parse_args().action
    if action == "split":
        split()
    restore(action == "check")
