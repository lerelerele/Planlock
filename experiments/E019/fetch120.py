"""Resumable download for the pinned 120B GGUF. Only publish verified bytes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
import argparse
import json
from pathlib import Path
import shutil
import threading
import time
from urllib.request import Request, urlopen

REVISION = "f59990363fbbb67f01bce03e5e7bf0929e3e320b"
NAME = "gpt-oss-120b-MXFP4.gguf"
URL = f"https://huggingface.co/ggml-org/gpt-oss-120b-GGUF/resolve/{REVISION}/{NAME}"
SIZE = 63387346208
SHA = "582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d"
MIB = 1024**2
BLOCK = 32 * MIB


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for data in iter(lambda: f.read(8 * MIB), b""):
            h.update(data)
        return h.hexdigest()


def verify(path):
    if path.stat().st_size != SIZE or digest(path) != SHA:
        raise ValueError("Invalid 120B model size or SHA-256")
    return {"name": NAME, "size": SIZE, "sha256": SHA, "revision": REVISION, "url": URL}


def fetch(start, end):
    req = Request(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=70) as response:
        if response.status != 206 or response.getheader("Content-Range") != f"bytes {start}-{end}/{SIZE}":
            raise ValueError("Invalid range")
        body = response.read(end - start + 1)
        if len(body) != end - start + 1:
            raise OSError("Truncated range")
        return body


def download(folder, workers):
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / NAME
    if target.exists():
        return verify(target)
    part = folder / (NAME + ".part")
    journal = folder / (NAME + ".chunks")
    blocks = range(0, SIZE, BLOCK)
    guard = threading.Lock()
    stop = threading.Event()
    completed = set()
    with part.open("r+b" if part.exists() else "w+b") as f, journal.open("a+", encoding="ascii") as j:
        j.seek(0)
        for line in j:
            try:
                offset, expected = line.strip().split()
                offset = int(offset)
            except ValueError:
                continue
            if offset in blocks:
                f.seek(offset)
                buf = f.read(min(BLOCK, SIZE - offset))
                if len(buf) == min(BLOCK, SIZE - offset) and sha256(buf).hexdigest() == expected:
                    completed.add(offset)
        if f.seek(0, 2) > SIZE:
            raise ValueError("Unexpected partial file size")
        j.write("\n")
        pending = [i for i in blocks if i not in completed]
        initial = SIZE - sum(min(BLOCK, SIZE - i) for i in pending)
        if shutil.disk_usage(folder).free < SIZE - initial + 5 * 1024**3:
            raise OSError("Insufficient disk space")
        started = last = time.monotonic()
        downloaded = 0
        print("resume", initial, "of", SIZE, "workers", workers, flush=True)

        def worker(offset):
            nonlocal downloaded, last
            if stop.is_set():
                return
            end = min(offset + BLOCK, SIZE) - 1
            for attempt in range(10):
                try:
                    data = fetch(offset, end)
                    break
                except (OSError, ValueError, HTTPException) as e:
                    print("retry", offset, attempt, type(e).__name__, getattr(e, "code", ""), flush=True)
                    if attempt == 9:
                        stop.set()
                        raise RuntimeError(f"Range unavailable at {offset}") from None
                    if stop.wait(min(30, 2**attempt)):
                        return
            checksum = sha256(data).hexdigest()
            with guard:
                f.seek(offset)
                f.write(data)
                f.flush()
                j.write(f"{offset} {checksum}\n")
                j.flush()
                downloaded += len(data)
                now = time.monotonic()
                total = initial + downloaded
                if now - last >= 7 or total == SIZE:
                    last = now
                    rate = downloaded / max(0.001, now - started)
                    print(time.strftime("%H:%M:%S"), f"{total/1e9:.2f}GB {total/SIZE:.1%}",
                          f"{rate/MIB:.1f}MiB/s {(SIZE-total)/rate:.0f}s remaining", flush=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, pending))
    print("verifying SHA256", flush=True)
    info = verify(part)
    part.rename(target)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=10, choices=range(1, 21))
    args = parser.parse_args()
    receipt = download(args.folder, args.workers)
    receipt["mtime_ns"] = (args.folder / NAME).stat().st_mtime_ns
    (args.folder / "verified120.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("OK", receipt["sha256"])
