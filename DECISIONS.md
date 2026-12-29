# Dziennik decyzji

## 1. Wybór zbioru: D4 BBBC005

- **Data:** 2026-12-12
- **Decyzja:** zbiór D4 BBBC005 (liczba komórek, regresja).
- **Rozważone alternatywy:** C1 LandCover.ai (segmentacja, więcej pracy przy maskach), D7 KonIQ-10k (zajęty w grupie), D11 Mall (zajęty w grupie, tylko 800 klatek treningowych z jednej kamery).
- **Uzasadnienie:** licencja CC0, etykiety pewne (zapisane w nazwach plików), zbiór pobiera się bez rejestracji, wymaga prostego pipeline'u regresyjnego.
- **Weryfikacja:** pobrano archiwum (1,9 GB), 19 200 obrazów zgodnie z opisem, wizualnie sprawdzone przykłady dla różnych liczb komórek i poziomów rozmycia.
- **Odnośnik:** `notebooks/01_eda.ipynb`, punkty 2-5 (kompletność, właściwości obrazów, rozkład targetu, przykłady).

## 2. Podział danych po scenach, ze stratyfikacją po liczbie komórek

- **Data:** 2026-12-12
- **Decyzja:** podział po scenach (liczba komórek + numer sceny), 17/4/4 scen na train/val/test w każdej z 24 wartości liczby komórek, ziarno 42 (`src/data/split.py`).
- **Rozważone alternatywy:** losowy podział po plikach.
- **Uzasadnienie:** każda scena występuje w kilkunastu poziomach rozmycia. Losowy podział wrzuciłby rozmyte wersje tego samego obrazu do train i test, co zawyżyłoby wynik. Podział po scenach usuwa ten wyciek, a stratyfikacja daje identyczny rozkład targetu we wszystkich zbiorach.
- **Odnośnik:** `src/data/split.py`, wynik w `data/splits.csv` (3264 / 768 / 768 obrazów); `notebooks/01_eda.ipynb`, punkt 8 (podobieństwo wersji tej samej sceny, symulacja losowego podziału).

## 3. Zakres danych: barwienie w1 i rozmycie ≤ 23

- **Data:** 2026-12-12 (wstępnie), 2026-12-29 (ostatecznie)
- **Decyzja:** tylko barwienie `w1` i poziomy rozmycia ≤ 23, razem 4 800 obrazów.
- **Rozważone alternatywy:** oba barwienia; wszystkie 16 poziomów rozmycia; zakres z pracy referencyjnej (Tiny-BBBC005: oba barwienia, rozmycia F1, F23 i F48, 3 600 obrazów).
- **Uzasadnienie:** w `w1` obiekty są małe i rozdzielone, a w `w2` zlewają się w duże plamy już przy kilkudziesięciu komórkach. Uwaga: strona zbioru opisuje `w1` jako barwienie całych komórek, a `w2` jako jąder, ale w plikach wygląda to odwrotnie. Ograniczenie rozmycia do ≤ 23 dopuszcza prowadzący.
- **Dlaczego nie zakres z pracy referencyjnej:** dokładnego podziału z pracy i tak nie da się odtworzyć z opisu, a losowanie osobno w każdej kombinacji barwienia i rozmycia dopuszcza wyciek scen. Porównanie z literaturą zostaje więc orientacyjne przy każdym zakresie, a węższy zakres daje prostszy projekt.
- **Odnośnik:** `notebooks/01_eda.ipynb`, punkty 6, 7 i 11; parametry `--stain` i `--max-blur` w `src/data/split.py`.

## 4. Baseline'y bez uczenia głębokiego: średnia z train i regresja liniowa na średniej jasności

- **Data:** 2026-12-19
- **Decyzja:** dwa baseline'y: (1) stała predykcja równa średniej liczbie komórek z train, (2) regresja liniowa na jednej cesze, średniej jasności obrazu.
- **Rozważone alternatywy:** tylko średnia z train; model bez pretrenowania; klasyczne liczenie obiektów po progowaniu.
- **Uzasadnienie:** średnia jasność koreluje z liczbą komórek na poziomie 0,999, więc sama średnia z train (MAE na val ok. 25,8) byłaby zbyt łatwym punktem odniesienia. Baseline liniowy ma na val MAE ok. 1,01 i RMSE ok. 1,36 i to jego sieć powinna pobić. Liczenie obiektów po progowaniu odpada, bo psuje się z rozmyciem (MAE ok. 3 dla F1 i ok. 8 dla F23).
- **Odnośnik:** `notebooks/01_eda.ipynb`, punkty 7 i 10.
