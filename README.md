# Predykcja anulowania rezerwacji hotelowej i wybór progu decyzyjnego według kosztu biznesowego

Projekt końcowy realizowany w ramach studiów podyplomowych Data Science.

## Autor

**Joanna Janik**

## 1. Opis projektu

Celem projektu jest opracowanie modelu uczenia maszynowego służącego do przewidywania prawdopodobieństwa anulowania rezerwacji hotelowej oraz określenie optymalnego progu decyzyjnego z uwzględnieniem przyjętego kosztu biznesowego błędnych klasyfikacji.

Problem analizowany jest z perspektywy hotelu, który chce wcześniej identyfikować rezerwacje zagrożone anulowaniem, aby lepiej zarządzać dostępnością pokoi i podejmować odpowiednie działania wobec klientów.

Projekt obejmuje analizę danych, ich przygotowanie, budowę i porównanie modeli predykcyjnych, walidację chronologiczną oraz optymalizację progu decyzyjnego.

## 2. Cel analizy

Główne cele projektu:

- identyfikacja czynników związanych z anulowaniem rezerwacji hotelowych,
- przeprowadzenie audytu jakości danych i eksploracyjnej analizy danych (EDA),
- przygotowanie danych do modelowania,
- opracowanie modeli przewidujących prawdopodobieństwo anulowania rezerwacji,
- porównanie jakości modeli przy wykorzystaniu odpowiednich metryk,
- przeprowadzenie walidacji z zachowaniem kolejności chronologicznej,
- wybór progu decyzyjnego na podstawie przyjętego kosztu biznesowego,
- ocena końcowego modelu na niezależnym zbiorze testowym.

Zmienną docelową jest `is_canceled`:

- `0` – rezerwacja nie została anulowana,
- `1` – rezerwacja została anulowana.

## 3. Zbiór danych

W projekcie wykorzystano zbiór **Hotel Booking Demand**, udostępniony w serwisie Kaggle.

Źródło danych:  
https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

Zbiór obejmuje rezerwacje dwóch rodzajów hoteli:

- City Hotel,
- Resort Hotel.

Dane dotyczą okresu od lipca 2015 r. do sierpnia 2017 r.

Oryginalny zbiór zawiera 119 390 obserwacji i 32 kolumny. Obejmuje informacje dotyczące m.in. czasu wyprzedzenia rezerwacji, długości pobytu, liczby gości, kraju pochodzenia klientów, kanału dystrybucji, rodzaju depozytu oraz specjalnych życzeń.

Po przygotowaniu danych utworzono dodatkowe cechy:

- `total_guests` – łączna liczba gości,
- `total_nights` – łączna liczba noclegów.

Zmienna `company` została przekształcona w zmienną binarną `has_company`, informującą o przypisaniu identyfikatora firmy.

## 4. Metodologia i zakres realizowanych prac

### 4.1. Audyt i eksploracyjna analiza danych (EDA)

Przeprowadzono analizę jakości i struktury danych, obejmującą:

- sprawdzenie wymiarów zbioru i typów zmiennych,
- analizę brakujących wartości,
- identyfikację duplikatów,
- analizę wartości odstających i nietypowych,
- analizę rozkładu zmiennej docelowej,
- analizę zależności między wybranymi cechami a anulowaniem rezerwacji.

Nie usuwano automatycznie identycznych rekordów, ponieważ zbiór nie zawiera jednoznacznego identyfikatora rezerwacji, który pozwalałby stwierdzić, czy powtórzone obserwacje odnoszą się do tej samej rezerwacji.

### 4.2. Czyszczenie i przygotowanie danych

Przeprowadzono przygotowanie danych do modelowania, obejmujące:

- przekształcenie identyfikatorów agentów i krajów do postaci zmiennych kategorycznych,
- przekształcenie kolumny `company` w zmienną `has_company`,
- oznaczenie ujemnej wartości ADR jako brakującej,
- pozostawienie wartości ADR równych zero,
- utworzenie dodatkowych cech opisujących liczbę gości i noclegów,
- usunięcie zmiennych mogących powodować wyciek informacji (data leakage), w tym informacji o statusie i zmianach rezerwacji, które nie powinny być wykorzystywane w przyjętym scenariuszu predykcji.

Nie usuwano automatycznie wszystkich obserwacji odstających ani rekordów zawierających braki danych.

### 4.3. Konfiguracja projektu

Parametry eksperymentu zostały zebrane w centralnym pliku `config.yaml`, który umożliwia zarządzanie konfiguracją projektu bez konieczności wprowadzania zmian w wielu miejscach kodu.

Plik zawiera:
- ustawienia losowości wykorzystywane podczas modelowania,
- proporcję podziału danych na zbiór treningowy i testowy,
- liczbę chronologicznych podziałów walidacyjnych,
- parametry modeli Logistic Regression i Random Forest,
- zakres testowanych progów decyzyjnych,
- scenariusze kosztów biznesowych.

Konfiguracja jest wczytywana w notatnikach i wykorzystywana do przekazywania odpowiednich parametrów do procesów przygotowania danych, modelowania i analizy wyników.

### 4.4. Podział danych i zapobieganie data leakage

W projekcie zastosowano chronologiczny podział danych na:

- zbiór treningowy – 95 572 obserwacje,
- zbiór testowy – 23 818 obserwacji.

Podział przeprowadzono według daty planowanego przyjazdu, zachowując zasadę, że dane treningowe obejmują wcześniejszy okres niż dane testowe.

Przyjęty punkt obserwacji odpowiada metodologii autorów zbioru, zgodnie z którą stan informacji o rezerwacji jest określany na dzień przed planowanym przyjazdem.

W celu ograniczenia ryzyka data leakage:

- zbiór testowy nie był wykorzystywany podczas trenowania modeli ani wyboru progu decyzyjnego,
- imputery i kodery były dopasowywane wyłącznie na danych treningowych,
- podczas walidacji krzyżowej preprocessing był dopasowywany osobno w każdym foldzie,
- predykcje OOF wykorzystano do wyboru progu decyzyjnego.

### 4.5. Preprocessing i przygotowanie cech

Do modelowania wykorzystano 28 cech objaśniających:

- 18 zmiennych numerycznych,
- 10 zmiennych kategorycznych.

Zastosowano następujące metody przetwarzania danych:

**Zmienne numeryczne:**
- uzupełnianie braków medianą,
- standaryzacja w modelu Logistic Regression,
- brak skalowania w modelu Random Forest.

**Zmienne kategoryczne:**
- uzupełnianie braków przy użyciu odpowiednich kategorii zastępczych,
- kodowanie metodą One-Hot Encoding.

Przetwarzanie danych zrealizowano z wykorzystaniem `Pipeline` i `ColumnTransformer` z biblioteki Scikit-learn.

### 4.6. Budowa i porównanie modeli

W projekcie porównano dwa modele klasyfikacyjne:

**Logistic Regression**
- model bazowy,
- pozwalający ocenić zależności między cechami a prawdopodobieństwem anulowania rezerwacji.

**Random Forest**
- model zespołowy oparty na drzewach decyzyjnych,
- wykorzystujący 300 drzew,
- umożliwiający identyfikację bardziej złożonych zależności w danych.

### 4.7. Walidacja modeli

Zastosowano pięć chronologicznych podziałów walidacyjnych.

Każdy kolejny fold obejmował wcześniejszy, rozszerzający się zbiór treningowy oraz późniejszy okres walidacyjny.

Modele oceniano za pomocą metryk:

- ROC AUC,
- Average Precision (AP).

Dla modelu Random Forest wygenerowano dodatkowo predykcje out-of-fold (OOF), obejmujące 80 180 obserwacji.

### 4.8. Wybór progu decyzyjnego według kosztu biznesowego

Zamiast automatycznie przyjmować standardowy próg 0,5, przeprowadzono analizę 100 progów decyzyjnych w zakresie od 0,01 do 1,00, z krokiem 0,01.

Przyjęto trzy scenariusze kosztowe:

| Scenariusz | Koszt FN | Koszt FP |
|---|---:|---:|
| Łagodny | 2 | 1 |
| Podstawowy | 5 | 1 |
| Surowszy | 10 | 1 |

Gdzie:

- FN (False Negative) – model nie przewiduje anulowania rezerwacji, która ostatecznie zostaje anulowana,
- FP (False Positive) – model przewiduje anulowanie rezerwacji, która ostatecznie nie zostaje anulowana.

Na potrzeby eksperymentu przyjęto uproszczone, umowne jednostki kosztu. Nie są one rzeczywistymi kosztami konkretnego hotelu.

Najkorzystniejsze progi uzyskane na podstawie predykcji OOF:

| Scenariusz | Wybrany próg | Łączny koszt |
|---|---:|---:|
| Łagodny (2:1) | 0,24 | 20 137 |
| Podstawowy (5:1) | 0,14 | 29 169 |
| Surowszy (10:1) | 0,10 | 34 978 |

W dalszej ocenie przyjęto scenariusz podstawowy (5:1) i próg decyzyjny 0,14.

### 4.9. Końcowa ocena modelu

Model Random Forest wytrenowano na całym zbiorze treningowym, a następnie oceniono na niezależnym zbiorze testowym, którego nie wykorzystywano do wyboru progu decyzyjnego.

Uzyskane wyniki:

| Metryka | Wynik |
|---|---:|
| ROC AUC | 0,8841 |
| Average Precision | 0,8425 |
| Precision | 0,5631 |
| Recall | 0,9810 |
| F1-score | 0,7155 |

Macierz pomyłek:

| | Predykcja: nieanulowana | Predykcja: anulowana |
|---|---:|---:|
| Rzeczywista: nieanulowana | 6 682 | 7 406 |
| Rzeczywista: anulowana | 185 | 9 545 |

Dla przyjętego scenariusza kosztowego 5:1 uzyskano:

- łączny koszt biznesowy: 8 331 jednostek,
- koszt na jedną rezerwację: 0,3498 jednostki.

Porównanie z prostymi strategiami bazowymi:

| Strategia | Koszt całkowity |
|---|---:|
| Brak reakcji | 48 650 |
| Reakcja na wszystkie rezerwacje | 14 088 |
| Random Forest | 8 331 |

Zastosowanie modelu Random Forest pozwoliło uzyskać redukcję umownego kosztu biznesowego o:

- 82,88% względem strategii braku reakcji,
- 40,86% względem strategii reagowania na wszystkie rezerwacje.

Wyniki wskazują, że dobór progu decyzyjnego z uwzględnieniem kosztów błędnych klasyfikacji może mieć istotne znaczenie dla praktycznego wykorzystania modelu.

## 5. Narzędzia i technologie

W projekcie wykorzystano:

- Python,
- Jupyter Notebook,
- Pandas,
- NumPy,
- Matplotlib,
- Scikit-learn,
- PyYAML,
- Joblib,
- Git i GitHub,
- Visual Studio Code.

## 6. Struktura repozytorium

```text
hotel-booking-cancellation-prediction/
│
├── README.md
├── requirements.txt
├── .gitignore
├── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 00_pozyskanie_danych.ipynb
│   ├── 01_eda.ipynb
│   ├── 02_przygotowanie_danych.ipynb
│   ├── 03_modelowanie.ipynb
│   └── 04_wyniki_i_wykresy.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── models.py
│   └── evaluation.py
│
└── outputs/
    ├── figures/
    ├── tables/
    └── models/
        ├── logistic_regression/
        │   └── model.joblib
        └── random_forest/
            └── model.joblib
```

Dane źródłowe i przetworzone znajdują się lokalnie w katalogu `data/` i nie są udostępniane w repozytorium GitHub.

Folder `outputs/` zawiera wyniki analiz, tabele, predykcje oraz wykresy wykorzystane w projekcie. Katalog `models/` jest przeznaczony na zapisane modele.

## 7. Odtworzenie projektu

Aby odtworzyć projekt:

1. Sklonować repozytorium.
2. Przygotować środowisko Python.
3. Sprawdzić i w razie potrzeby dostosować parametry eksperymentu w pliku `config.yaml`.
4. Zainstalować wymagane biblioteki:

```bash
pip install -r requirements.txt
```

5. Pobrać zbiór Hotel Booking Demand z Kaggle:

https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

6. Umieścić plik `hotel_bookings.csv` w katalogu:

```text
data/raw/hotel_bookings.csv
```

7. Uruchamiać notebooki w kolejności od `00_pozyskanie_danych.ipynb` do `04_wyniki_i_wykresy.ipynb`.

Dane nie są przechowywane w repozytorium ze względu na ich rozmiar i sposób zarządzania plikami źródłowymi.

## 8. Ograniczenia projektu

- Przyjęte koszty FN i FP są scenariuszami umownymi, a nie rzeczywistymi kosztami hotelu.
- Wyniki odnoszą się do historycznego zbioru rezerwacji i nie gwarantują identycznej jakości predykcji w innych obiektach lub okresach.
- Część wartości odstających pozostawiono w zbiorze, jeżeli nie było wystarczających podstaw do uznania ich za błędne.
- Wyniki modelu zależą od jakości i zakresu dostępnych danych.
- Ocena końcowa została przeprowadzona na historycznym zbiorze testowym, a nie w rzeczywistym środowisku operacyjnym hotelu.

## 9. Źródło naukowe

Antonio, N., de Almeida, A., Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49.

https://doi.org/10.1016/j.dib.2018.11.126

Zbiór danych został udostępniony w serwisie Kaggle i opiera się na danych opisanych w powyższej publikacji.

## 10. Status projektu

**Etap modelowania i oceny predykcyjnej został przeprowadzony.**

Wybrano model Random Forest oraz próg decyzyjny 0,14 w podstawowym scenariuszu kosztowym 5:1.

Uzyskane wyniki wskazują na możliwość wykorzystania modelowania predykcyjnego do wspierania zarządzania ryzykiem anulacji rezerwacji hotelowych.

Trwa końcowe porządkowanie repozytorium i dokumentacji projektu.
