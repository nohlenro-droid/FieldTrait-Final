"""Obtain exact FieldTrait weights; verify SHA-256 before replacing any file."""
import argparse
import csv
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = {
    "yolov8s-worldv2.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt",
    "weights/clip/ViT-B-32.pt": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
}
PROJECT = {
    "models/final/FieldTrait_full_finetune_export/efficientnet_b0_full_finetune_multitask_v1.pt",
    "models/final/species/species_b0_best_model.pt",
}


def valid(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().lower() == sha.lower()


def obtain(destination, size, sha, local=None, url=None):
    if valid(destination, size, sha):
        print("[OK] Existing:", destination.name)
        return
    if local is None and url is None:
        raise RuntimeError("Missing authorized project checkpoint: " + destination.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as handle:
        temp = Path(handle.name)
    try:
        if local is not None:
            if not valid(local, size, sha):
                raise RuntimeError("Source file missing or hash mismatch: " + local.name)
            shutil.copyfile(local, temp)
        else:
            print("[DOWNLOAD]", destination.name, flush=True)
            request = Request(url, headers={"User-Agent": "FieldTrait-model-setup/1.0"})
            with urlopen(request, timeout=90) as response, temp.open("wb") as out:
                total = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > size:
                        raise RuntimeError("Download exceeds expected size: " + destination.name)
                    out.write(chunk)
        if not valid(temp, size, sha):
            raise RuntimeError("Size or SHA-256 mismatch: " + destination.name)
        temp.replace(destination)
        print("[OK] Verified:", destination.name)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--project-model-dir", type=Path, help="Directory with the two authorized project checkpoint files")
    sources.add_argument("--project-release-url", help="Confirmed GitHub release download base URL, ending in the release tag")
    args = parser.parse_args()
    release = args.project_release_url
    if release and not release.startswith("https://github.com/nohlenro-droid/FieldTrait-Final/releases/download/"):
        parser.error("Use the confirmed FieldTrait GitHub release download base URL.")
    with (ROOT / "models/weights_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    paths = [row["RelativePath"].replace("\\", "/") for row in rows]
    if len(paths) != 4 or set(paths) != (set(UPSTREAM) | PROJECT):
        raise RuntimeError("Unexpected checkpoint manifest.")
    for row, rel in zip(rows, paths):
        destination = ROOT / rel
        if rel in UPSTREAM:
            local, url = None, UPSTREAM[rel]
        else:
            local = args.project_model_dir / destination.name if args.project_model_dir else None
            url = release.rstrip("/") + "/" + destination.name if release else None
        obtain(destination, int(row["SizeBytes"]), row["SHA256"], local, url)
    print("All four checkpoints verified. Run scripts/verify_setup.py next.")


if __name__ == "__main__":
    main()
