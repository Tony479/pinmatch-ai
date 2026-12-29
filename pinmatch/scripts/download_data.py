"""Download MicroLens-50K from its official site.

The server is slow per connection, so files are fetched in 1 MB chunks over a
few connections. Finished chunks stay on disk: run the script again after an
interruption and it carries on where it stopped. Uses curl, which ships with
Windows 10 and later, macOS and most Linux systems.

    python -m pinmatch.scripts.download_data
"""

import re
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from pinmatch.config import RAW_DIR

BASE = "https://recsys.westlake.edu.cn/MicroLens-50k-Dataset"
FILES = ["MicroLens-50k_pairs.csv", "MicroLens-50k_titles.csv", "MicroLens-50k_covers.zip"]
CHUNK = 1024 * 1024
CONNECTIONS = 6


def remote_size(url):
    headers = subprocess.run(
        ["curl", "-sSfI", "--retry", "5", "-m", "120", url], capture_output=True, text=True, check=True
    ).stdout
    return int(re.search(r"content-length:\s*(\d+)", headers, re.I).group(1))


def fetch_chunk(url, start, end, path):
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return expected
    partial = path.with_suffix(".partial")
    for attempt in range(8):
        result = subprocess.run(
            ["curl", "-sSf", "-r", f"{start}-{end}", "--speed-limit", "500", "--speed-time", "60",
             "-o", str(partial), url],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and partial.stat().st_size == expected:
            partial.replace(path)
            return expected
        print(f"  retrying bytes {start}: {result.stderr.strip()}", flush=True)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download bytes {start}-{end} of {url}")


def download(name):
    url, target = f"{BASE}/{name}", RAW_DIR / name
    size = remote_size(url)
    if target.exists() and target.stat().st_size == size:
        print(f"{name}: already downloaded")
        return
    parts_dir = RAW_DIR / f"{name}.parts"
    parts_dir.mkdir(exist_ok=True)
    ranges = [(s, min(s + CHUNK, size) - 1) for s in range(0, size, CHUNK)]
    paths = [parts_dir / f"{i:05d}" for i in range(len(ranges))]
    done, began = 0, time.time()
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        jobs = [pool.submit(fetch_chunk, url, s, e, p) for (s, e), p in zip(ranges, paths)]
        for job in as_completed(jobs):
            done += job.result()
            print(f"{name}: {done / 1e6:.0f}/{size / 1e6:.0f} MB after {time.time() - began:.0f}s", flush=True)
    with open(target, "wb") as out:
        for path in paths:
            with open(path, "rb") as part:
                shutil.copyfileobj(part, out)
    shutil.rmtree(parts_dir)


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for file_name in FILES:
        download(file_name)
    with zipfile.ZipFile(RAW_DIR / FILES[-1]) as archive:
        names = archive.namelist()
        print(len(names), "entries in the cover archive, for example", names[:5])
