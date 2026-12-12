"""Tworzy podział train/val/test dla BBBC005 i zapisuje go do data/splits.csv.
Nazwa pliku zawiera wszystkie etykiety, np.:
SIMCEPImages_B13_C53_F4_s11_w1.TIF
C53 -> 53 komórki (target), F4 -> poziom rozmycia,
s11 -> numer sceny, w1 -> barwienie (w1 = jądra, w2 = całe komórki)

Ta sama scena (C, s) występuje w wielu poziomach rozmycia. Dlatego dzielimy
po scenach, a nie po pojedynczych plikach: wszystkie rozmycia jednej sceny
trafiają do tego samego zbioru, więc nie ma wycieku między train i test.
W każdej liczbie komórek jest 25 scen -> 17 train / 4 val / 4 test,
więc rozkład targetu jest identyczny we wszystkich zbiorach.

Uruchomienie:
python src/data/split.py --stain 1 --max-blur 23 --seed 42
"""
import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

PATTERN = re.compile(r"_C(\d+)_F(\d+)_s(\d+)_w(\d)\.TIF$", re.IGNORECASE)
N_VAL, N_TEST = 4, 4


def parse_name(name):
    """Zwraca (count, blur, site, stain) z nazwy pliku albo None."""
    m = PATTERN.search(name)
    if m is None:
        return None
    count, blur, site, stain = (int(g) for g in m.groups())
    return count, blur, site, stain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="data/raw/BBBC005_v1_images")
    parser.add_argument("--out", default="data/splits.csv")
    parser.add_argument("--stain", type=int, default=1, choices=[1, 2])
    parser.add_argument("--max-blur", type=int, default=23)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 1. Wczytanie i filtrowanie plików
    rows = []
    for path in sorted(Path(args.images_dir).glob("*.TIF")):
        parsed = parse_name(path.name)
        if parsed is None:
            continue
        count, blur, site, stain = parsed
        if stain == args.stain and blur <= args.max_blur:
            rows.append({"file": path.name, "count": count, "blur": blur,
                         "site": site, "stain": stain})

    # 2. Losowy podział scen osobno dla każdej liczby komórek
    sites_per_count = defaultdict(set)
    for r in rows:
        sites_per_count[r["count"]].add(r["site"])

    rng = random.Random(args.seed)
    split_of_scene = {}
    for count in sorted(sites_per_count):
        sites = sorted(sites_per_count[count])
        rng.shuffle(sites)
        for i, site in enumerate(sites):
            if i < N_TEST:
                split = "test"
            elif i < N_TEST + N_VAL:
                split = "val"
            else:
                split = "train"
            split_of_scene[(count, site)] = split

    for r in rows:
        r["split"] = split_of_scene[(r["count"], r["site"])]

    # 3. Kontrola wycieku: każda scena musi być w dokładnie jednym zbiorze
    splits_per_scene = defaultdict(set)
    for r in rows:
        splits_per_scene[(r["count"], r["site"])].add(r["split"])
    assert all(len(s) == 1 for s in splits_per_scene.values()), "Wyciek scen!"

    # 4. Zapis i podsumowanie
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for name in ("train", "val", "test"):
        n = sum(r["split"] == name for r in rows)
        print(f"{name:5s}: {n} obrazów")
    print(f"Zapisano {args.out}")


if __name__ == "__main__":
    main()
