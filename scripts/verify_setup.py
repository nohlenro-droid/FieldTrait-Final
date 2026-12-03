"""Verify local FieldTrait artifacts without loading model checkpoints or sending API requests."""
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    errors = []
    print("Python:", sys.version.split()[0])
    with (ROOT / "models/weights_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            relative = row["RelativePath"].replace("\\", "/")
            path = ROOT / relative
            if not path.is_file():
                errors.append("Missing: " + relative)
            elif path.stat().st_size != int(row["SizeBytes"]) or sha256(path).lower() != row["SHA256"].lower():
                errors.append("Size or hash mismatch: " + relative)
            else:
                print("[OK]", relative)
    for relative in ("app/backend/main.py", "app/frontend/index.html",
                     "data/metadata/target_transform_v1.json",
                     "data/splits/fieldtrait_split_v1.csv"):
        if not (ROOT / relative).is_file():
            errors.append("Missing: " + relative)
        else:
            print("[OK]", relative)
    try:
        with zipfile.ZipFile(ROOT / "results/FieldTrait_species_final_test_export.zip") as archive:
            names = [n for n in archive.namelist() if Path(n).name == "species_metadata.csv"]
            if len(names) != 1:
                raise ValueError("Expected exactly one species metadata file")
            with archive.open(names[0]) as f:
                rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
            if {int(row["species_id"]) for row in rows} != set(range(1000)) or len(rows) != 1000:
                raise ValueError("Expected 1000 unique species IDs from 0 to 999")
            print("[OK] Species metadata: 1000 classes")
    except (OSError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        errors.append("Species metadata validation failed: " + str(exc))
    if errors:
        for error in errors:
            print("[FAIL]", error)
        return 1
    print("All artifact checks passed. This is not an inference or installation test.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
