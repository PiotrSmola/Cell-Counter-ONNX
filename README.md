# Cell-Counter-ONNX

Projekt z przedmiotu **Analiza i Przetwarzanie Obrazów (AiPO)**, kategoria D (regresja z obrazu).
Model liczy komórki na syntetycznych obrazach mikroskopowych ze zbioru **BBBC005**.
Pipeline: transfer learning (ResNet18, PyTorch) → eksport do ONNX → kwantyzacja INT8 → API w Dockerze.

Autor: Piotr Smoła, grupa Lab 2

## Zbiór danych

- **BBBC005 v1** z Broad Bioimage Benchmark Collection: https://bbbc.broadinstitute.org/BBBC005
- 19 200 obrazów 696×520 w skali szarości, licencja CC0
- Target: liczba komórek na obrazie (od 1 do 100), zapisana w nazwie pliku
- Dane nie są przechowywane w repozytorium. Pobiera je skrypt (poniżej).

## Szybki start

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

python src/data/download.py   # pobiera i rozpakowuje dane do data/raw/
python src/data/split.py      # tworzy podział train/val/test w data/splits.csv
```

Analiza danych: `notebooks/01_eda.ipynb` (uruchamiać po pobraniu danych i utworzeniu podziału).

PyTorch (potrzebny tylko do treningu) instaluje się osobno według instrukcji z https://pytorch.org,
w wariancie pasującym do sprzętu: CUDA 12.8 lub nowsza dla kart RTX 50xx, zwykła paczka dla CPU i Apple M.

## Trening

```bash
python src/baseline.py --split val
python src/train.py --name frozen_lr1e-2 --strategy frozen --lr 1e-2
python src/train.py --name finetune_lr1e-3 --strategy finetune --lr 1e-3
```

Urządzenie wybiera się samo (CUDA, Apple M albo CPU). Wagi trafiają do `runs/<name>/best.pt`, wyniki wszystkich
uruchomień do `experiments/runs.csv`.

## Struktura

```
src/data/         pobieranie danych i podział
src/              preprocessing, dataset, model, trening
experiments/      log uruchomień i historia epok
notebooks/        EDA i eksperymenty
models/           wagi modeli (PyTorch, ONNX)
reports/          raporty, prezentacje
reports/figures/  wykresy generowane przez notebooki i skrypty
tests/            testy pytest
docs/             lista kontrolna wymagań
```

Dokumenty projektu: [PLAN.md](PLAN.md) (plan i terminy), [DECISIONS.md](DECISIONS.md) (dziennik decyzji),
[AI_USAGE.md](AI_USAGE.md) (użycie narzędzi AI), [docs/WYMAGANIA.md](docs/WYMAGANIA.md) (wymagania prowadzącego).

## Status

- [x] Wybór zbioru i deklaracja
- [x] Pobieranie danych i podział ze stałym ziarnem
- [x] EDA
- [ ] Baseline i transfer learning (Checkpoint 1, 07.01.2027)
- [ ] ONNX, INT8, benchmark (Checkpoint 2, 14.01.2027)
- [ ] API, Docker, testy (21.01.2027)
