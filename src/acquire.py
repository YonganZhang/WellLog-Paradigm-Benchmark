"""Verify the official competition training split and the Zenodo LAS reference."""
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
LOCAL = Path.home() / "datasets/petro/force2020-full-20261009"
COMMIT = "c8d01ee92c1c8e1ecba36f96cca6ea7b689338a1"
TRAIN = ("https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/"
         + COMMIT + "/lithology_competition/data/train.zip")
LAS = ("https://zenodo.org/records/4351156/files/"
       "LAS_files_Force_2020_all_wells_train_test_blind_hidden_final.zip?download=1")
CHECKS = {"train.zip": "e996c8466f2d0dc7116daa71485cc90c31fcfac6345a5bb33165026478b642e9",
          "train.csv": "f72eaa9d4d30b0990b553333baaac7d129f2a2c5bce96fd580b31592658641da",
          "las.zip": "da0d72d5783a780ac71779453d9fbfbf"}


def digest(path, algo="sha256"):
    h = hashlib.new(algo)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def validate():
    for name, checksum in CHECKS.items():
        path = RAW / name
        if digest(path, "md5" if name == "las.zip" else "sha256") != checksum:
            raise ValueError(f"Source check failed for {path}")
    with zipfile.ZipFile(RAW / "train.zip") as archive:
        with archive.open("train.csv") as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
            if h.hexdigest() != CHECKS["train.csv"]:
                raise ValueError("Training split differs from archive")


def acquire():
    RAW.mkdir(exist_ok=True)
    for name, url in [("train.zip", TRAIN), ("train.csv", None), ("las.zip", LAS)]:
        path = RAW / name
        if path.exists():
            continue
        tmp = path.with_suffix(".part-" + path.suffix[1:])
        if name.startswith("train") and (LOCAL / name).is_file():
            shutil.copyfile(LOCAL / name, tmp)
        elif url:
            with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
        else:
            with zipfile.ZipFile(RAW / "train.zip") as z, z.open(name) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
        if digest(tmp, "md5" if name == "las.zip" else "sha256") != CHECKS[name]:
            raise ValueError(f"Incomplete or mismatched {tmp}")
        tmp.replace(path)
    validate()
    receipt = dict(doi="10.5281/zenodo.4351156", competition_commit=COMMIT,
                   train_url=TRAIN, las_url=LAS, zenodo_las_md5=CHECKS["las.zip"],
                   sha256={name: digest(RAW / name) for name in CHECKS},
                   bytes={name: (RAW / name).stat().st_size for name in CHECKS})
    (RAW / "sources.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    acquire()
