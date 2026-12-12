# Pobiera zbiór BBBC005 (obrazy) i rozpakowuje go do data/raw/.
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.broadinstitute.org/bbbc/BBBC005/BBBC005_v1_images.zip"
RAW_DIR = Path("data/raw")
ZIP_PATH = RAW_DIR / "BBBC005_v1_images.zip"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Pobieramy tylko, jeśli archiwum jeszcze nie istnieje (ok. 1,9 GB).
    if not ZIP_PATH.exists():
        print(f"Pobieram {URL} ...")
        urllib.request.urlretrieve(URL, ZIP_PATH)
    else:
        print(f"Archiwum już jest: {ZIP_PATH}")

    # Rozpakowanie tworzy folder data/raw/BBBC005_v1_images/ z plikami .TIF
    print("Rozpakowuję ...")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(RAW_DIR)

    n = len(list((RAW_DIR / "BBBC005_v1_images").glob("*.TIF")))
    print(f"Gotowe: {n} obrazów (oczekiwane 19200).")


if __name__ == "__main__":
    main()
