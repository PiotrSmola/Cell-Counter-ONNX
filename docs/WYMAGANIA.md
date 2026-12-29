# Wymagania prowadzącego: lista kontrolna

Źródła: „Projekt AiPO – wymagania i kategorie tematów” oraz „Zbiory danych do projektów AiPO” (dr inż. Michał Kępski).
Kolumna „Gdzie” wskazuje planowane miejsce w repozytorium. Statusy aktualizować na bieżąco.

## Zasady ogólne

| Wymóg | Gdzie / jak | Status |
| --- | --- | --- |
| Projekt indywidualny, zbiór z listy, jeden zbiór na studenta w grupie | D4 BBBC005, grupa 2 | zrobione |
| Model bazowy z listy dla kategorii D (dowolny backbone z kategorii A + warstwa regresyjna) | `resnet18` | planowane |
| Trening mieści się w darmowym GPU, pomiary czasu inferencji na CPU | `src/benchmark.py` | do zrobienia |
| Deklaracja użycia AI w raporcie, odpowiedzialność za każdą linię kodu | `AI_USAGE.md`, raport | w toku |
| Historia commitów od deklaracji, nie jeden commit na końcu | regularne commity | w toku |

## Obowiązkowy pipeline

| Nr | Wymóg | Gdzie | Status |
| --- | --- | --- | --- |
| 1 | Podział train/val/test ze stałym ziarnem | `src/data/split.py` | zrobione |
| 1 | Test nieużywany do doboru hiperparametrów | `src/train.py`, `src/evaluate.py` | do zrobienia |
| 1 | EDA: rozkład targetu, przykłady, niezbalansowanie, duplikaty, wycieki | `notebooks/01_eda.ipynb` | zrobione |
| 2 | Dwie strategie: zamrożony backbone + nowa warstwa vs fine-tuning | `src/train.py` | zrobione |
| 2 | Baseline bez uczenia głębokiego | `src/baseline.py` | zrobione |
| 2 | Krzywe uczenia i metryka kategorii na teście (MAE, RMSE) | `reports/figures/`, `reports/checkpoint1.md` | krzywe zrobione, test do zrobienia |
| 3 | `torch.onnx.export` z dynamicznym batchem; opset i typ eksportera w raporcie | `src/export_onnx.py` | do zrobienia |
| 3 | `onnx.checker`, zrzut z Netron (wejście i wyjście) | `reports/figures/` | do zrobienia |
| 4 | Zgodność PyTorch i ONNX Runtime na całym teście: max i średnia różnica, `assert_allclose(rtol=1e-3, atol=1e-5)`, odsetek zgodnych predykcji | `src/check_onnx.py`, `tests/` | do zrobienia |
| 4 | Analiza rozbieżnych predykcji, jeśli wystąpią | raport | do zrobienia |
| 5 | Benchmark: PyTorch CPU, ORT FP32, ORT INT8 w jednym skrypcie na tych samych wejściach | `src/benchmark.py` | do zrobienia |
| 5 | Warm-up ≥ 10, pomiarów ≥ 100, mediana i p95 w ms, batch 1 i 8, jawna liczba wątków | `src/benchmark.py` | do zrobienia |
| 5 | Tabela: model CPU, RAM, rozmiary plików modeli w MB | raport | do zrobienia |
| 6 | `quantize_static` z kalibracją na 100-500 próbkach z train | `src/quantize.py` | do zrobienia |
| 6 | `quantize_dynamic` dla porównania | `src/quantize.py` | do zrobienia |
| 6 | Metryka przed i po; przy dużym spadku analiza i próba naprawy | raport | do zrobienia |
| 7 | `POST /predict`, `GET /health`, `GET /model-info` (wariant, wersja, metryki z testu) | `api/` | do zrobienia |
| 7 | Walidacja wejścia: zły format lub za duży plik zwraca 4xx | `api/` | do zrobienia |
| 7 | Preprocessing w API bez PyTorch/torchvision + test zgodności z treningowym | `src/preprocessing.py`, `tests/` | do zrobienia |
| 8 | `docker compose up` jednym poleceniem | `docker-compose.yml` | do zrobienia |
| 8 | Obraz z onnxruntime, bez PyTorcha i CUDA; rozmiar obrazu w raporcie | `Dockerfile` | do zrobienia |
| 8 | Model ładowany raz przy starcie, wariant wybierany zmienną środowiskową | `api/` | do zrobienia |
| 9 | pytest: zgodność ONNX oraz `/predict` na 2-3 przykładowych wejściach z repo | `tests/` | do zrobienia |
| 10 | README z instrukcją od zera na czystej maszynie | `README.md` | wersja startowa |
| 10 | Raport 6-10 stron według szablonu | `reports/` | do zrobienia |

## Dodatkowe pliki w repozytorium

| Wymóg | Gdzie | Status |
| --- | --- | --- |
| `DECISIONS.md`: min. 8 wpisów (data, decyzja, alternatywy, uzasadnienie, odnośnik do eksperymentu) | `DECISIONS.md` | 6 z 8 |
| Log eksperymentów: CSV lub MLflow, wszystkie uruchomienia, także nieudane | `experiments/runs.csv` | w toku |
| Analiza błędów: 10 najgorszych przykładów z testu z własnym komentarzem | `reports/` | do zrobienia |
| `AI_USAGE.md`: narzędzia, zakres, min. jeden przykład pomyłki AI i sposób wykrycia | `AI_USAGE.md` | w toku |

## Wymagania do EDA (z listy zbiorów)

| Wymóg | Gdzie | Status |
| --- | --- | --- |
| Cechy danych: rozkład celu, przykłady, rozdzielczość, niezbalansowanie, duplikaty | EDA, punkty 2-5 i 9 | zrobione |
| Wynik referencyjny: metryka, wartość, model, sposób podziału, źródło | EDA, punkt 11 | zrobione |
| Oficjalny podział: czy istnieje, czy etykiety testu są publiczne | EDA, punkt 11 | zrobione |
| Konieczność podziału specyficznego z uzasadnieniem | EDA, punkt 8 | zrobione |

## Kategoria D: regresja z obrazu

| Wymóg | Gdzie | Status |
| --- | --- | --- |
| Metryki główne: MAE i RMSE w jednostkach targetu (liczba komórek) | `src/evaluate.py` | do zrobienia |
| `/predict` zwraca wartość liczbową | `api/` | do zrobienia |
| Błąd kwantyzacji wyrażony w jednostkach targetu | `src/quantize.py`, raport | do zrobienia |
| Normalizacja targetu i jej odwrócenie w API | `src/train.py`, `api/` | do zrobienia |

## Checkpointy

| Termin | W repozytorium | Prezentacja |
| --- | --- | --- |
| 07.01.2027 | kod, checkpoint wag PyTorch, metryki, raport z treningu z własnymi wnioskami | 4-5 slajdów: analiza danych, uczenie w PyTorch, wyniki; PDF dzień wcześniej |
| 14.01.2027 | eksport ONNX, test zgodności, model INT8, benchmark | 4-5 slajdów: eksport do ONNX i porównanie z PyTorch; PDF dzień wcześniej |
| 21.01.2027 | ukończony projekt | informacja do prowadzącego na Teams |

Na zajęciach każdy student prezentuje, 4 minuty na osobę.

## Obrona (15-20 minut, bez asystentów AI)

1. **Uruchomienie od zera (3 min).** Prowadzący klonuje repo i uruchamia `docker compose up` według README. Jeśli nie działa, obrona jest przerwana.
2. **Predykcja na danych prowadzącego (2 min).** Własne próbki spoza zbioru wysłane do `/predict`. Trzeba zinterpretować wynik i ocenić jego wiarygodność.
3. **Prezentacja (4 min, maks. 5 slajdów).** Zbiór i jego pułapka, kluczowe decyzje, tabela benchmarku, wynik kwantyzacji.
4. **Pytania (6 min).** Wyjaśnienie wskazanego pliku linia po linii, potem pytania z dowolnego etapu.
