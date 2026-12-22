"""
Étape 2 – Calcul hors ligne des variables comportementales.

Transforme le jeu de transactions brutes (data/raw/) en un jeu enrichi de
variables (data/processed/) utilisable par les modèles.

Principe fondamental : chaque variable d'une transaction est calculée
UNIQUEMENT à partir d'informations disponibles au moment de l'autorisation,
c'est-à-dire de la transaction elle-même et des transactions STRICTEMENT
ANTÉRIEURES. Aucune information future n'est utilisée (pas de fuite
d'information). Le test tests/test_features.py le vérifie automatiquement.

Familles de variables (voir FEATURE_GROUPS) :
    1. Transaction : montant, nuit, week-end, canal, pays, catégorie de commerçant
    2. Client      : nombre de transactions et montant moyen sur 1, 7 et 30 jours,
                     écart du montant à la moyenne, vélocité (10 min, 1 h),
                     temps écoulé depuis la transaction précédente,
                     premier passage chez ce terminal
    3. Appareil    : appareil apparu pour ce client depuis moins de 24 h
    4. Terminal    : activité et taux de fraude sur 1, 7 et 30 jours, calculés
                     avec un DÉLAI D'ÉTIQUETAGE de 7 jours (seules les fraudes
                     déjà confirmées au moment de la transaction sont utilisées)

Colonnes volontairement EXCLUES des variables :
    - TX_FRAUD_SCENARIO : révèle directement l'étiquette
    - DEVICE_ID brut    : les appareils frauduleux portent des noms spécifiques
                          dans le simulateur (« ATO-… », « FRAUD-… »)
    - CUSTOMER_ID, TERMINAL_ID, TRANSACTION_ID : identifiants, sans valeur
                          prédictive généralisable

Utilisation :
    python -m src.features.build_features
    python -m src.features.build_features --input data/raw/transactions_enriched.parquet
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paramètres (repris à l'identique par le pipeline temps réel de l'étape 4)
# ---------------------------------------------------------------------------
CUSTOMER_WINDOWS_DAYS = [1, 7, 30]
TERMINAL_WINDOWS_DAYS = [1, 7, 30]
VELOCITY_WINDOWS = {"10MIN": "10min", "1H": "1h"}
LABEL_DELAY_DAYS = 7                      # délai de confirmation des fraudes
NEW_DEVICE_HORIZON = pd.Timedelta(days=1)
MAX_SECONDS_SINCE_LAST_TX = 30 * 86_400   # plafond : 30 jours
NIGHT_HOURS = (0, 6)                      # [0 h, 6 h[

MERCHANT_CATEGORIES = ["grocery", "restaurant", "fashion", "electronics", "travel", "gaming", "luxury"]

FEATURE_GROUPS = {
    "transaction": [
        "TX_AMOUNT",
        "TX_DURING_NIGHT",
        "TX_DURING_WEEKEND",
        "TX_IS_CNP",
        "TX_IS_FOREIGN",
        *[f"MERCHANT_{c.upper()}" for c in MERCHANT_CATEGORIES],
    ],
    "customer": [
        *[f"CUSTOMER_NB_TX_{w}D" for w in CUSTOMER_WINDOWS_DAYS],
        *[f"CUSTOMER_AVG_AMOUNT_{w}D" for w in CUSTOMER_WINDOWS_DAYS],
        "CUSTOMER_AMOUNT_RATIO_30D",
        *[f"CUSTOMER_NB_TX_{k}" for k in VELOCITY_WINDOWS],
        "CUSTOMER_SECONDS_SINCE_LAST_TX",
        "CUSTOMER_NEW_TERMINAL",
    ],
    "device": [
        "DEVICE_NEW_24H",
    ],
    "terminal": [
        *[f"TERMINAL_NB_TX_{w}D" for w in TERMINAL_WINDOWS_DAYS],
        *[f"TERMINAL_RISK_{w}D" for w in TERMINAL_WINDOWS_DAYS],
    ],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]

# Variables « de base » (sans historique) : utilisées pour l'expérience d'ablation
BASE_FEATURES = FEATURE_GROUPS["transaction"]

# Colonnes conservées pour l'analyse, mais qui ne doivent JAMAIS entrer dans un modèle
META_COLUMNS = ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID",
                "TX_TIME_DAYS", "TX_FRAUD", "TX_FRAUD_SCENARIO"]
FORBIDDEN_FEATURES = ["TX_FRAUD", "TX_FRAUD_SCENARIO", "DEVICE_ID",
                      "CUSTOMER_ID", "TERMINAL_ID", "TRANSACTION_ID"]


# ---------------------------------------------------------------------------
# 1. Variables propres à la transaction
# ---------------------------------------------------------------------------
def add_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    hour = df["TX_DATETIME"].dt.hour
    df["TX_DURING_NIGHT"] = ((hour >= NIGHT_HOURS[0]) & (hour < NIGHT_HOURS[1])).astype("int8")
    df["TX_DURING_WEEKEND"] = (df["TX_DATETIME"].dt.weekday >= 5).astype("int8")

    if "TX_CHANNEL" in df:   # jeu enrichi
        df["TX_IS_CNP"] = (df["TX_CHANNEL"] == "CNP").astype("int8")
        df["TX_IS_FOREIGN"] = (df["TX_COUNTRY"] != "FR").astype("int8")
        for c in MERCHANT_CATEGORIES:
            df[f"MERCHANT_{c.upper()}"] = (df["MERCHANT_CATEGORY"] == c).astype("int8")
    else:                    # jeu de base : ces informations n'existent pas
        df["TX_IS_CNP"] = 0
        df["TX_IS_FOREIGN"] = 0
        for c in MERCHANT_CATEGORIES:
            df[f"MERCHANT_{c.upper()}"] = 0
    return df


# ---------------------------------------------------------------------------
# Outil : agrégat glissant par entité sur une fenêtre temporelle
# ---------------------------------------------------------------------------
def _rolling_by_entity(df: pd.DataFrame, entity: str, column: str, window: str,
                       how: str, closed: str) -> np.ndarray:
    """
    Agrégat (somme ou nombre) de `column` sur `window`, par entité.
    closed="left"  : fenêtre [t - window, t[  -> transactions strictement antérieures
    closed="right" : fenêtre ]t - window, t]  -> inclut la transaction courante
    Le DataFrame doit être trié par (entity, TX_DATETIME). Renvoie un tableau
    aligné sur les lignes du DataFrame.
    """
    rolled = (
        df.set_index("TX_DATETIME")
          .groupby(entity, sort=False)[column]
          .rolling(window, closed=closed)
    )
    values = rolled.sum() if how == "sum" else rolled.count()
    return values.to_numpy()


# ---------------------------------------------------------------------------
# 2. Variables du client (historique strictement antérieur)
# ---------------------------------------------------------------------------
def add_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["CUSTOMER_ID", "TX_DATETIME", "TRANSACTION_ID"], kind="stable").reset_index(drop=True)

    for w in CUSTOMER_WINDOWS_DAYS:
        nb = _rolling_by_entity(df, "CUSTOMER_ID", "TX_AMOUNT", f"{w}D", "count", "left")
        total = _rolling_by_entity(df, "CUSTOMER_ID", "TX_AMOUNT", f"{w}D", "sum", "left")
        nb = np.nan_to_num(nb, nan=0.0)
        df[f"CUSTOMER_NB_TX_{w}D"] = nb.astype("int32")
        with np.errstate(invalid="ignore", divide="ignore"):
            df[f"CUSTOMER_AVG_AMOUNT_{w}D"] = np.where(nb > 0, total / nb, 0.0)

    # Écart du montant à l'habitude : 1 = montant habituel ; sans historique, 1 par convention
    avg30 = df["CUSTOMER_AVG_AMOUNT_30D"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        df["CUSTOMER_AMOUNT_RATIO_30D"] = np.where(avg30 > 0, df["TX_AMOUNT"].to_numpy() / avg30, 1.0)

    # Vélocité : nombre de transactions antérieures sur une courte période
    for key, window in VELOCITY_WINDOWS.items():
        nb = _rolling_by_entity(df, "CUSTOMER_ID", "TX_AMOUNT", window, "count", "left")
        df[f"CUSTOMER_NB_TX_{key}"] = np.nan_to_num(nb, nan=0.0).astype("int32")

    # Temps écoulé depuis la transaction précédente du client (plafonné)
    delta = df.groupby("CUSTOMER_ID", sort=False)["TX_TIME_SECONDS"].diff()
    df["CUSTOMER_SECONDS_SINCE_LAST_TX"] = delta.fillna(MAX_SECONDS_SINCE_LAST_TX).clip(upper=MAX_SECONDS_SINCE_LAST_TX)

    # Premier passage du client chez ce terminal
    df["CUSTOMER_NEW_TERMINAL"] = (
        df.groupby(["CUSTOMER_ID", "TERMINAL_ID"], sort=False).cumcount() == 0
    ).astype("int8")
    return df


# ---------------------------------------------------------------------------
# 3. Variables de l'appareil
# ---------------------------------------------------------------------------
def add_device_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEVICE_NEW_24H = 1 si l'appareil utilisé est apparu pour la première fois
    pour ce client il y a moins de 24 h (y compris lors de cette transaction).
    Le min() sur le groupe vaut toujours la première apparition, qui est
    antérieure ou égale à la transaction courante : aucune information future.
    Paiements de proximité (pas d'appareil) : 0.
    """
    if "DEVICE_ID" not in df:
        df["DEVICE_NEW_24H"] = 0
        return df
    has_device = df["DEVICE_ID"].notna()
    first_seen = (
        df.loc[has_device]
          .groupby(["CUSTOMER_ID", "DEVICE_ID"], sort=False)["TX_DATETIME"]
          .transform("min")
    )
    new = pd.Series(0, index=df.index, dtype="int8")
    new.loc[has_device] = ((df.loc[has_device, "TX_DATETIME"] - first_seen) < NEW_DEVICE_HORIZON).astype("int8")
    df["DEVICE_NEW_24H"] = new
    return df


# ---------------------------------------------------------------------------
# 4. Variables du terminal, avec délai d'étiquetage
# ---------------------------------------------------------------------------
def add_terminal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pour une transaction au temps t, on ne connaît que les fraudes confirmées,
    c'est-à-dire survenues avant t - LABEL_DELAY_DAYS. Les agrégats portent donc
    sur la fenêtre ]t - délai - w, t - délai].
    Calcul : agrégat sur (délai + w) jours moins agrégat sur délai jours.
    La transaction courante apparaît dans les deux fenêtres et s'annule.
    """
    df = df.sort_values(["TERMINAL_ID", "TX_DATETIME", "TRANSACTION_ID"], kind="stable").reset_index(drop=True)
    d = LABEL_DELAY_DAYS
    nb_delay = _rolling_by_entity(df, "TERMINAL_ID", "TX_FRAUD", f"{d}D", "count", "right")
    fraud_delay = _rolling_by_entity(df, "TERMINAL_ID", "TX_FRAUD", f"{d}D", "sum", "right")

    for w in TERMINAL_WINDOWS_DAYS:
        nb_full = _rolling_by_entity(df, "TERMINAL_ID", "TX_FRAUD", f"{d + w}D", "count", "right")
        fraud_full = _rolling_by_entity(df, "TERMINAL_ID", "TX_FRAUD", f"{d + w}D", "sum", "right")
        nb = np.rint(nb_full - nb_delay)
        fraud = np.rint(fraud_full - fraud_delay)
        df[f"TERMINAL_NB_TX_{w}D"] = nb.astype("int32")
        with np.errstate(invalid="ignore", divide="ignore"):
            df[f"TERMINAL_RISK_{w}D"] = np.where(nb > 0, fraud / nb, 0.0)
    return df


# ---------------------------------------------------------------------------
# Pipeline complet
# ---------------------------------------------------------------------------
def build_features(transactions: pd.DataFrame) -> pd.DataFrame:
    df = transactions.copy()
    df = add_transaction_features(df)
    df = add_customer_features(df)
    df = add_device_features(df)
    df = add_terminal_features(df)
    df = df.sort_values(["TX_DATETIME", "TRANSACTION_ID"], kind="stable").reset_index(drop=True)

    features = df[FEATURES].astype("float32")
    assert not features.isna().any().any(), "valeurs manquantes dans les variables"
    assert not set(FEATURES) & set(FORBIDDEN_FEATURES), "colonne interdite utilisée comme variable"
    return pd.concat([df[META_COLUMNS], features], axis=1)


def print_summary(out: pd.DataFrame, elapsed: float) -> None:
    print(f"\nTransactions          : {len(out):,}".replace(",", " "))
    print(f"Variables calculées   : {len(FEATURES)}")
    for group, cols in FEATURE_GROUPS.items():
        print(f"  {group:<11} ({len(cols):>2}) : {', '.join(cols)}")
    print("\nMoyenne de quelques variables par scénario (0 = légitime) :")
    cols = ["CUSTOMER_AMOUNT_RATIO_30D", "CUSTOMER_NB_TX_10MIN", "CUSTOMER_NEW_TERMINAL",
            "DEVICE_NEW_24H", "TERMINAL_RISK_7D"]
    print(out.groupby("TX_FRAUD_SCENARIO")[cols].mean().round(3).to_string())
    print(f"\nTemps de calcul       : {elapsed:.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calcul hors ligne des variables comportementales")
    parser.add_argument("--input", default="data/raw/transactions.parquet")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output or Path("data/processed") / src.name.replace("transactions", "features"))
    dst.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Lecture de {src}...")
    tx = pd.read_parquet(src)
    print("Calcul des variables...")
    out = build_features(tx)
    out.to_parquet(dst, index=False)
    print_summary(out, time.time() - t0)
    print(f"Fichier écrit         : {dst}")


if __name__ == "__main__":
    main()
