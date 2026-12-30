import pandas as pd


# funkcja tworząca dodatkowe cechy rezerwacji
def utworz_cechy_rezerwacji(df: pd.DataFrame) -> pd.DataFrame:

    wymagane_kolumny = [
        "adults",
        "children",
        "babies",
        "stays_in_weekend_nights",
        "stays_in_week_nights"
    ]

    brakujace_kolumny = [
        kolumna for kolumna in wymagane_kolumny
        if kolumna not in df.columns
    ]

    if brakujace_kolumny:
        raise ValueError(
            f"Brak wymaganych kolumn: {brakujace_kolumny}"
        )

    dane = df.copy()

    # utworzenie łącznej liczby gości
    dane["total_guests"] = (
        dane["adults"] +
        dane["children"] +
        dane["babies"]
    )

    # utworzenie łącznej liczby noclegów
    dane["total_nights"] = (
        dane["stays_in_weekend_nights"] +
        dane["stays_in_week_nights"]
    )

    return dane