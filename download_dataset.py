"""Download all 48 records and expert annotations from PhysioNet MIT-BIH."""
from pathlib import Path
import wfdb

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mitdb"
RECORDS = [
    "100","101","102","103","104","105","106","107","108","109","111","112",
    "113","114","115","116","117","118","119","121","122","123","124","200",
    "201","202","203","205","207","208","209","210","212","213","214","215",
    "217","219","220","221","222","223","228","230","231","232","233","234"
]

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading the complete MIT-BIH Arrhythmia Database (48 recordings)…")
    print("This is approximately 74 MB compressed / 104 MB uncompressed.")
    wfdb.dl_database("mitdb", dl_dir=str(DATA_DIR), records=RECORDS, annotators=["atr"])
    missing = [r for r in RECORDS if not all((DATA_DIR / f"{r}.{ext}").exists() for ext in ("hea","dat","atr"))]
    if missing:
        raise RuntimeError("Some record files are missing: " + ", ".join(missing))
    print(f"Download complete: {len(RECORDS)} recordings with .hea, .dat and .atr files.")
    print(f"Dataset folder: {DATA_DIR}")

if __name__ == "__main__":
    main()
