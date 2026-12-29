# Raport z treningu (Checkpoint 1, 07.01.2027)

Szablon do uzupełnienia po treningu. Liczby wpisywać tylko takie, które da się odtworzyć skryptami z repozytorium.

## 1. Dane

- Zbiór, zakres i podział: patrz `notebooks/01_eda.ipynb` i `DECISIONS.md` (wpisy 2 i 3).
- Liczba obrazów train / val / test:
- Preprocessing (rozdzielczość wejścia, kanały, normalizacja):
- Normalizacja targetu:

## 2. Baseline'y bez uczenia głębokiego

| Baseline | MAE val | RMSE val | MAE test | RMSE test |
| --- | --- | --- | --- | --- |
| Średnia z train | | | | |
| Regresja liniowa na średniej jasności | | | | |

## 3. Transfer learning: porównanie strategii

Model bazowy:

| Strategia | Uczone warstwy | Epoki | LR | MAE val | RMSE val |
| --- | --- | --- | --- | --- | --- |
| A: zamrożony backbone + nowa warstwa końcowa | | | | | |
| B: fine-tuning | | | | | |

Krzywe uczenia: `reports/figures/`

## 4. Wynik na zbiorze testowym

Model wybrany na podstawie val:

| Model | MAE test | RMSE test |
| --- | --- | --- |
| | | |

MAE na teście według poziomu rozmycia:

| F1 | F4 | F7 | F10 | F14 | F17 | F20 | F23 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | |

Wynik referencyjny z literatury i ograniczenia porównania: patrz EDA, punkt 11.

## 5. Wnioski własne

Do napisania samodzielnie, na przykład:

- która strategia wygrała i o ile, czy różnica jest większa niż rozrzut między uruchomieniami,
- czy sieć pobiła baseline liniowy na jasności i co to mówi o tym, czego się nauczyła,
- jak błąd zależy od rozmycia i od liczby komórek,
- co nie zadziałało (odnośniki do `experiments/runs.csv`).
