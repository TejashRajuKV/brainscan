"""Fetch the published study weights, keeping local training outputs intact."""
import csv
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

BASE_URL = "https://github.com/Janci-Kundana/brainscan/releases/download/v1.0.0"
EXTRA_URL = "https://github.com/Janci-Kundana/brainscan/releases/download/v1.1.0"
DIRECTORY = Path(__file__).resolve().parents[2] / "checkpoints"
CHECKSUMS = {
    filename: digest
    for digest, filename in (
        line.split() for line in Path(__file__).with_name("SHA256SUMS.txt").read_text().splitlines()
    )
}


def _validate(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {path}. Move any custom weights aside and retry.")


def ensure_checkpoint(name: str) -> Path:
    """Return a verified release file, downloading only if absent."""
    filename = f"kaggle_{name}_unique_clean_s42_f0_best.pt"
    if filename not in CHECKSUMS:
        raise ValueError(f"No published checkpoint for {name!r}")
    return _fetch(filename, CHECKSUMS[filename], BASE_URL)


def _fetch(filename: str, digest: str, base_url: str) -> Path:
    path = DIRECTORY / filename
    if path.exists():
        _validate(path, digest)
        return path

    DIRECTORY.mkdir(parents=True, exist_ok=True)
    url = f"{base_url}/{filename}"
    print(f"Downloading {filename} ...", flush=True)
    with tempfile.TemporaryDirectory(dir=DIRECTORY) as folder:
        temp = Path(folder) / filename
        try:
            with urlopen(url, timeout=90) as response, temp.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        except OSError as exc:
            raise RuntimeError(f"Could not download {url} to {path}. Retry or copy the file manually. {exc}") from exc
        _validate(temp, digest)
        if path.exists():
            _validate(path, digest)
        else:
            temp.replace(path)
    return path


SEEDS = (42, 123, 2026)


def seed_digests():
    """Read the pinned study hashes independently of local checkpoint locations."""
    with (Path(__file__).resolve().parents[2] / 'docs/study/checkpoints.csv').open() as stream:
        return {f"kaggle_{r['model']}_unique_clean_s{r['seed']}_f0_best.pt": r['sha256']
                for r in csv.DictReader(stream)}


def seed_checkpoint(name, seed):
    if seed == 42:
        return ensure_checkpoint(name)
    filename = f'kaggle_{name}_unique_clean_s{seed}_f0_best.pt'
    digest = seed_digests().get(filename)
    if not digest or seed not in SEEDS:
        raise ValueError('Unknown study checkpoint')
    study = DIRECTORY.parent / 'kaggle_runs/study_123_2026'
    group = 'medvit_outputs' if name == 'medvit_v2' else 'benchmark_outputs'
    for path in (DIRECTORY / filename, study / group / 'checkpoints' / filename):
        if path.is_file():
            _validate(path, digest)
            return path
    return _fetch(filename, digest, EXTRA_URL)
