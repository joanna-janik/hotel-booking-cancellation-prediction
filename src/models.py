
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# funkcja tworząca preprocessing
def utworz_preprocessor(
    kolumny_numeryczne,
    kolumny_kategoryczne,
    skaluj_numeryczne=True
):
    # przygotowanie pipeline'u dla cech numerycznych
    kroki_numeryczne = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if skaluj_numeryczne:
        kroki_numeryczne.append(
            ("scaler", StandardScaler())
        )

    pipeline_numeryczny = Pipeline(steps=kroki_numeryczne)

    # przygotowanie pipeline'u dla pozostałych cech kategorycznych
    kolumny_kat_pozostale = [
        kolumna for kolumna in kolumny_kategoryczne
        if kolumna not in ["agent", "country"]
    ]

    pipeline_kategoryczny = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Brak danych"
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # przygotowanie pipeline'u dla agenta
    pipeline_agent = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Brak przypisanego agenta"
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # przygotowanie pipeline'u dla kraju
    pipeline_country = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Nieznany kraj"
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # połączenie wszystkich transformacji
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeryczne", pipeline_numeryczny, kolumny_numeryczne),
            ("kategoryczne", pipeline_kategoryczny, kolumny_kat_pozostale),
            ("agent", pipeline_agent, ["agent"]),
            ("country", pipeline_country, ["country"])
        ],
        remainder="drop"
    )

    return preprocessor


# funkcja tworząca model Logistic Regression
def utworz_model_logistyczny(
    kolumny_numeryczne,
    kolumny_kategoryczne,
    config
):
    parametry = config["models"]["logistic_regression"]

    preprocessor = utworz_preprocessor(
        kolumny_numeryczne,
        kolumny_kategoryczne,
        skaluj_numeryczne=True
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=parametry["max_iter"],
            random_state=parametry["random_state"]
        ))
    ])

    return model


# funkcja tworząca model Random Forest
def utworz_model_random_forest(
    kolumny_numeryczne,
    kolumny_kategoryczne,
    config
):
    parametry = config["models"]["random_forest"]

    preprocessor = utworz_preprocessor(
        kolumny_numeryczne,
        kolumny_kategoryczne,
        skaluj_numeryczne=False
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=parametry["n_estimators"],
            random_state=parametry["random_state"],
            n_jobs=parametry["n_jobs"]
        ))
    ])

    return model
