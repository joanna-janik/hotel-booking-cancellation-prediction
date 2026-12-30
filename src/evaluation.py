import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# funkcja generująca predykcje out-of-fold
def generuj_predykcje_oof(model, X, y, foldy):

    predykcje_oof = np.full(len(X), np.nan)

    for nr, (indeksy_train, indeksy_valid) in enumerate(
        foldy, start=1
    ):
        # utworzenie niezależnej kopii modelu
        model_fold = clone(model)

        # trenowanie na wcześniejszych obserwacjach
        model_fold.fit(
            X.iloc[indeksy_train],
            y.iloc[indeksy_train]
        )

        # obliczenie prawdopodobieństwa anulacji
        prawdopodobienstwa = model_fold.predict_proba(
            X.iloc[indeksy_valid]
        )[:, 1]

        # zapis predykcji walidacyjnych
        predykcje_oof[indeksy_valid] = prawdopodobienstwa

        print(f"Zakończono fold {nr}.")

    # wyodrębnienie obserwacji z predykcjami OOF
    maska_oof = ~np.isnan(predykcje_oof)
    indeksy_oof = np.flatnonzero(maska_oof)

    y_oof = y.iloc[indeksy_oof]
    prawdopodobienstwa_oof = predykcje_oof[maska_oof]

    return y_oof, prawdopodobienstwa_oof


# funkcja obliczająca koszty dla różnych progów decyzyjnych
def oblicz_koszty_biznesowe(
    y_rzeczywiste,
    prawdopodobienstwa,
    scenariusze_kosztowe,
    progi_decyzyjne
):

    wyniki_kosztowe = []

    for nazwa, koszty in scenariusze_kosztowe.items():

        for prog in progi_decyzyjne:

            # przygotowanie przewidywanych klas
            y_przewidywane = (
                prawdopodobienstwa >= prog
            ).astype(int)

            # obliczenie liczby błędów
            FN = (
                (y_rzeczywiste == 1) &
                (y_przewidywane == 0)
            ).sum()

            FP = (
                (y_rzeczywiste == 0) &
                (y_przewidywane == 1)
            ).sum()

            # obliczenie łącznego kosztu
            koszt_calkowity = (
                FN * koszty["koszt_FN"] +
                FP * koszty["koszt_FP"]
            )

            wyniki_kosztowe.append({
                "Scenariusz": nazwa,
                "Prog": prog,
                "FN": FN,
                "FP": FP,
                "Koszt_calkowity": koszt_calkowity,
                "Koszt_na_rezerwacje": (
                    koszt_calkowity / len(y_rzeczywiste)
                )
            })

    return pd.DataFrame(wyniki_kosztowe)


# funkcja wybierająca progi o najniższym koszcie
def wybierz_najlepsze_progi(tabela_kosztow):

    minimalne_koszty = (
        tabela_kosztow.groupby("Scenariusz")["Koszt_calkowity"]
        .transform("min")
    )

    najlepsze_progi = tabela_kosztow.loc[
        tabela_kosztow["Koszt_calkowity"] == minimalne_koszty
    ].copy()

    najlepsze_progi = najlepsze_progi.sort_values(
        ["Scenariusz", "Prog"]
    ).reset_index(drop=True)

    return najlepsze_progi


# funkcja oceniająca model przy wybranym progu decyzyjnym
def ocen_model(
    y_rzeczywiste,
    prawdopodobienstwa,
    prog_decyzyjny,
    koszt_FN=5,
    koszt_FP=1
):

    # przygotowanie przewidywanych klas
    y_przewidywane = (
        prawdopodobienstwa >= prog_decyzyjny
    ).astype(int)

    # przygotowanie macierzy pomyłek
    tn, fp, fn, tp = confusion_matrix(
        y_rzeczywiste,
        y_przewidywane,
        labels=[0, 1]
    ).ravel()

    # obliczenie kosztu biznesowego
    koszt_calkowity = (
        fn * koszt_FN +
        fp * koszt_FP
    )

    return {
        "Prog_decyzyjny": prog_decyzyjny,
        "ROC_AUC": roc_auc_score(
            y_rzeczywiste, prawdopodobienstwa
        ),
        "Average_Precision": average_precision_score(
            y_rzeczywiste, prawdopodobienstwa
        ),
        "Precision": precision_score(
            y_rzeczywiste, y_przewidywane
        ),
        "Recall": recall_score(
            y_rzeczywiste, y_przewidywane
        ),
        "F1_score": f1_score(
            y_rzeczywiste, y_przewidywane
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Koszt_biznesowy": koszt_calkowity,
        "Koszt_na_rezerwacje": (
            koszt_calkowity / len(y_rzeczywiste)
        )
    }


# funkcja porównująca strategie biznesowe
def porownaj_strategie(
    y_rzeczywiste,
    y_przewidywane,
    koszt_FN=5,
    koszt_FP=1
):

    liczba_anulacji = (y_rzeczywiste == 1).sum()
    liczba_nieanulowanych = (y_rzeczywiste == 0).sum()

    # obliczenie kosztów strategii bazowych
    koszt_brak_reakcji = liczba_anulacji * koszt_FN
    koszt_reakcja_wszystkie = liczba_nieanulowanych * koszt_FP

    # obliczenie błędów modelu
    fn = (
        (y_rzeczywiste == 1) &
        (y_przewidywane == 0)
    ).sum()

    fp = (
        (y_rzeczywiste == 0) &
        (y_przewidywane == 1)
    ).sum()

    koszt_modelu = fn * koszt_FN + fp * koszt_FP

    # przygotowanie porównania
    porownanie = pd.DataFrame({
        "Strategia": [
            "Brak reakcji",
            "Reakcja na wszystkie",
            "Random Forest"
        ],
        "Koszt calkowity": [
            koszt_brak_reakcji,
            koszt_reakcja_wszystkie,
            koszt_modelu
        ]
    })

    # obliczenie oszczędności względem strategii bazowych
    porownanie["Oszczednosc_vs_brak_reakcji (%)"] = (
        (koszt_brak_reakcji - porownanie["Koszt calkowity"])
        / koszt_brak_reakcji * 100
    )

    porownanie["Oszczednosc_vs_reakcja_wszystkie (%)"] = (
        (koszt_reakcja_wszystkie - porownanie["Koszt calkowity"])
        / koszt_reakcja_wszystkie * 100
    )

    return porownanie