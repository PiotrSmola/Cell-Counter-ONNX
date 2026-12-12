# Dziennik decyzji

## 1. Wybór zbioru: D4 BBBC005

- **Data:** 2026-12-12
- **Decyzja:** zbiór D4 BBBC005 (liczba komórek, regresja).
- **Rozważone alternatywy:** C1 LandCover.ai (segmentacja, więcej pracy przy maskach), D7 KonIQ-10k (zajęty w grupie), D11 Mall (zajęty w grupie, tylko 800 klatek treningowych z jednej kamery).
- **Uzasadnienie:** licencja CC0, etykiety pewne (zapisane w nazwach plików), zbiór pobiera się bez rejestracji, wymaga prostego pipeline'u regresyjnego.
- **Weryfikacja:** pobrano archiwum (1,9 GB), 19 200 obrazów zgodnie z opisem, wizualnie sprawdzone przykłady dla różnych liczb komórek i poziomów rozmycia.
- **Odnośnik:** EDA (do uzupełnienia: `notebooks/`).

## 2. Podział danych po scenach, ze stratyfikacją po liczbie komórek

- **Data:** 2026-12-12
- **Decyzja:** podział po scenach (liczba komórek + numer sceny), 17/4/4 scen na train/val/test w każdej z 24 wartości liczby komórek, ziarno 42 (`src/data/split.py`).
- **Rozważone alternatywy:** losowy podział po plikach.
- **Uzasadnienie:** każda scena występuje w kilkunastu poziomach rozmycia. Losowy podział wrzuciłby rozmyte wersje tego samego obrazu do train i test, co zawyżyłoby wynik. Podział po scenach usuwa ten wyciek, a stratyfikacja daje identyczny rozkład targetu we wszystkich zbiorach.
- **Odnośnik:** `src/data/split.py`, wynik w `data/splits.csv` (3264 / 768 / 768 obrazów).

## 3. Zakres danych: barwienie w1 i rozmycie ≤ 23 (wstępnie)

- **Data:** 2026-12-12
- **Decyzja:** wstępnie tylko barwienie `w1` (jądra) i poziomy rozmycia ≤ 23, razem 4 800 obrazów.
- **Rozważone alternatywy:** oba barwienia; wszystkie 16 poziomów rozmycia.
- **Uzasadnienie:** jądra są małe i dobrze rozdzielone, a całe komórki (`w2`) przy dużej liczbie mocno na siebie nachodzą. Ograniczenie rozmycia dopuszcza prowadzący. **Do potwierdzenia** po znalezieniu wyniku referencyjnego w literaturze: zakres danych trzeba dopasować do pracy, z którą będę się porównywać.
- **Odnośnik:** EDA (do uzupełnienia: `notebooks/`), parametry `--stain` i `--max-blur` w `src/data/split.py`.
