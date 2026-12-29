# Plan pracy

Plan od deklaracji do obrony. Każdy etap kończy się rzeczami, które prowadzący sprawdza w repozytorium.
Szczegółowa lista wymagań z odnośnikami do plików jest w `docs/WYMAGANIA.md`.

## Terminy

| Data | Co |
| --- | --- |
| 22.12.2026 | Deklaracja kategorii i zbioru + link do repo wysłane do prowadzącego |
| 06.01.2027 | Prezentacja nr 1 w PDF do prowadzącego (`2026_AiPO_Projekt_0701_Piotr_Smola.pdf`) |
| 07.01.2027 | Checkpoint 1: kod, model PyTorch, metryki, raport z treningu |
| 13.01.2027 | Prezentacja nr 2 w PDF do prowadzącego (`2026_AiPO_Projekt_1401_Piotr_Smola.pdf`) |
| 14.01.2027 | Checkpoint 2: ONNX, test zgodności, INT8, benchmark |
| 21.01.2027 | Ukończony projekt w repo + informacja do prowadzącego na Teams |
| sesja | Obrona: `docker compose up`, własne próbki prowadzącego, prezentacja (maks. 5 slajdów), pytania |

## Etap 0: deklaracja (do 22.12)

- [x] Wybór zbioru D4 BBBC005 i wpis w arkuszu
- [x] Repozytorium, skrypty pobierania i podziału danych
- [ ] Wiadomość do prowadzącego z kategorią, zbiorem i linkiem do repo

## Etap 1: dane i trening (do 07.01, Checkpoint 1)

Proponowana kolejność, każdy punkt to osobny commit lub kilka.

1. **EDA** (`notebooks/01_eda.ipynb`)
   - [x] uruchomić notebook lokalnie i zapisać go z wynikami
   - [ ] przeczytać wnioski, poprawić własnymi słowami
   - [ ] potwierdzić zakres danych (decyzja nr 3 w `DECISIONS.md`)
2. **Preprocessing** (`src/preprocessing.py`)
   - [ ] jedna funkcja `preprocess(image) -> np.ndarray` napisana w NumPy/Pillow, bez PyTorcha
   - [ ] ta sama funkcja używana w treningu i później w API, żeby test zgodności preprocessingu był formalnością
   - [ ] decyzje: rozdzielczość wejścia, powielenie kanału szarości do 3 kanałów, normalizacja
3. **Dataset i baseline'y** (`src/dataset.py`, `src/baseline.py`)
   - [ ] `Dataset` czytający `data/splits.csv`
   - [ ] baseline 1: średnia z train
   - [ ] baseline 2: regresja liniowa na średniej jasności (patrz EDA, punkt 10)
4. **Trening** (`src/train.py`)
   - [ ] ResNet18 z jednym wyjściem, normalizacja targetu (parametry zapisane do pliku JSON)
   - [ ] strategia A: zamrożony backbone + nowa warstwa końcowa
   - [ ] strategia B: fine-tuning ostatnich bloków lub całości
   - [ ] automatyczny wybór urządzenia (cuda / mps / cpu), stałe ziarno
   - [ ] log każdego uruchomienia do `experiments/runs.csv`, także nieudanych
   - [ ] krzywe uczenia zapisane do `reports/figures/`
5. **Ewaluacja** (`src/evaluate.py`)
   - [ ] MAE i RMSE na teście w liczbie komórek, osobno dla każdego poziomu rozmycia
   - [ ] hiperparametry dobierane tylko na val, test uruchamiany raz na końcu
   - [ ] analiza błędów: 10 najgorszych przykładów z testu z własnym komentarzem
6. **Oddanie**
   - [ ] checkpoint wag w `models/` (ResNet18 to ok. 45 MB, mieści się w zwykłym gicie)
   - [ ] raport z treningu z własnymi wnioskami (`reports/checkpoint1.md`)
   - [ ] prezentacja 4-5 slajdów: zbiór i jego pułapka, EDA, dwie strategie, wyniki
   - [ ] wpisy w `DECISIONS.md` i `AI_USAGE.md` na bieżąco

## Etap 2: ONNX, INT8, benchmark (do 14.01, Checkpoint 2)

1. **Eksport** (`src/export_onnx.py`)
   - [ ] `torch.onnx.export` z dynamicznym rozmiarem batcha
   - [ ] wersja opset i typ eksportera zapisane do raportu
   - [ ] `onnx.checker`, zrzut z Netron z wejściem i wyjściem modelu
2. **Zgodność PyTorch i ONNX Runtime** (`src/check_onnx.py`, potem test w `tests/`)
   - [ ] cały zbiór testowy, nie jeden przykład
   - [ ] maksymalna i średnia różnica wyjść, `np.testing.assert_allclose(rtol=1e-3, atol=1e-5)`
   - [ ] odsetek zgodnych predykcji końcowych (po zaokrągleniu do całych komórek)
3. **Kwantyzacja** (`src/quantize.py`)
   - [ ] statyczna `quantize_static`, kalibracja na 100-500 próbkach z train
   - [ ] dynamiczna `quantize_dynamic` dla porównania
   - [ ] MAE i RMSE przed i po, błąd kwantyzacji w liczbie komórek
   - [ ] jeśli spadek jest duży: analiza i próba naprawy (per-channel, wykluczenie wrażliwych węzłów)
4. **Benchmark CPU** (`src/benchmark.py`)
   - [ ] jeden skrypt, te same wejścia: PyTorch CPU (`eval` + `torch.inference_mode`), ORT FP32, ORT INT8
   - [ ] warm-up ≥ 10, pomiarów ≥ 100, mediana i p95 w ms, batch 1 i 8, jawna liczba wątków
   - [ ] tabela: model CPU, RAM, rozmiary plików modeli w MB
5. **Oddanie**
   - [ ] prezentacja 4-5 slajdów: eksport, zgodność, kwantyzacja, benchmark

## Etap 3: API, Docker, testy, raport (do 21.01)

1. **API** (`api/`)
   - [ ] FastAPI: `POST /predict`, `GET /health`, `GET /model-info` (wariant, wersja, metryki z testu)
   - [ ] walidacja wejścia: zły format lub za duży plik zwraca 4xx
   - [ ] preprocessing bez PyTorcha, odwrócenie normalizacji targetu, przycięcie wyniku do ≥ 0
   - [ ] test zgodności preprocessingu z wersją treningową
2. **Docker**
   - [ ] `docker compose up` jednym poleceniem, port 8000
   - [ ] obraz tylko z onnxruntime, bez PyTorcha i CUDA, rozmiar obrazu w raporcie
   - [ ] model ładowany raz przy starcie, wariant FP32/INT8 wybierany zmienną środowiskową
   - [ ] obraz bazowy wieloarchitekturowy, bez `platform: linux/amd64` (obrona może być na Macu M1)
3. **Testy** (`tests/`)
   - [ ] pytest: zgodność ONNX, `/predict` na 2-3 przykładowych obrazach dołączonych do repo
4. **Dokumentacja**
   - [ ] README z instrukcją od zera na czystej maszynie
   - [ ] raport 6-10 stron według szablonu prowadzącego
   - [ ] `DECISIONS.md`: minimum 8 wpisów, każdy z odnośnikiem do eksperymentu
   - [ ] `AI_USAGE.md` kompletny
5. **Próba generalna**
   - [ ] `git clone` do pustego folderu i `docker compose up` według README
   - [ ] informacja do prowadzącego na Teams
6. **Obrona**
   - [ ] osobna prezentacja, maks. 5 slajdów: zbiór i jego pułapka, kluczowe decyzje, tabela benchmarku, wynik kwantyzacji
   - [ ] powtórka kodu plik po pliku, bez pomocy AI

## Decyzje do podjęcia

Kandydaci na kolejne wpisy w `DECISIONS.md`. Każdą warto poprzeć małym eksperymentem na val.

| Decyzja | Opcje | Uwagi |
| --- | --- | --- |
| Zakres danych | `w1`, F ≤ 23 albo zakres Tiny-BBBC005 (oba barwienia, F1/F23/F48) | od tego zależy, jak blisko da się porównać z literaturą |
| Rozdzielczość wejścia | 224×224, 256×256, 384×512 | przy 100 komórkach małe wejście zlewa jądra; praca referencyjna używa 256×256 |
| Kanały | powielenie szarości do 3 kanałów albo zmiana pierwszej warstwy | powielenie jest prostsze i zachowuje wagi pretrenowane |
| Normalizacja targetu | dzielenie przez 100 albo standaryzacja na train | parametry muszą trafić do API |
| Funkcja straty | MSE, L1, Huber | metryka to MAE i RMSE |
| Zakres fine-tuningu | ostatni blok, dwa bloki, całość | wymagane porównanie z zamrożonym backbone'em |
| Augmentacje | odbicia i obroty o 90° | bez wycinania fragmentów: crop zmienia liczbę komórek na obrazie |
| Augmentacja jasności | tak albo nie | sprawdza, czy model liczy obiekty, czy mierzy jasność (EDA, punkt 10) |
| Próg „spadku po INT8” | wzrost MAE w komórkach albo względny | wymóg mówi o 2 pkt proc., co pasuje do klasyfikacji; przy regresji warto dopytać prowadzącego |
| Format odpowiedzi `/predict` | liczba zmiennoprzecinkowa, zaokrąglona, obie | |

## Ryzyka

- **Obraz spoza domeny na obronie.** Dane są syntetyczne, a liczbę komórek zdradza sama jasność. Na prawdziwym
  zdjęciu mikroskopowym wynik będzie niewiarygodny i trzeba umieć to wyjaśnić. Do repo warto dołączyć
  2-3 obrazy testowe o różnym rozmyciu.
- **Baseline trudny do pobicia.** Regresja liniowa na średniej jasności ma MAE około 1 komórki. Jeśli sieć
  nie zejdzie niżej, to też jest wynik, ale wymaga uczciwego opisu.
- **INT8 na innym procesorze.** Benchmark jest z własnego komputera. Na Macu prowadzącego czasy będą inne.
- **RTX 50xx.** Wymaga PyTorcha z CUDA 12.8 lub nowszą (sprawdzone: PyTorch 2.12 z CUDA 13.2).
