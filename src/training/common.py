"""
Outils communs à l'étape 3 : chargement des données, découpage temporel,
système de règles de référence et métriques d'évaluation.
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features.build_features import FEATURE_GROUPS, FEATURES

# ---------------------------------------------------------------------------
# Découpage temporel (section 5.1) : jamais de découpage aléatoire
# ---------------------------------------------------------------------------
TRAIN_START = pd.Timestamp("2026-01-01")
WARMUP_END = pd.Timestamp("2026-02-01")   # fin de la période de démarrage à froid
VAL_START = pd.Timestamp("2026-05-01")
TEST_START = pd.Timestamp("2026-06-01")

TARGET = "TX_FRAUD"
SCENARIO = "TX_FRAUD_SCENARIO"


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_split(path: str = "data/processed/features_enriched.parquet", drop_warmup: bool = False) -> Split:
    df = pd.read_parquet(path)
    start = WARMUP_END if drop_warmup else TRAIN_START
    train = df[(df["TX_DATETIME"] >= start) & (df["TX_DATETIME"] < VAL_START)]
    val = df[(df["TX_DATETIME"] >= VAL_START) & (df["TX_DATETIME"] < TEST_START)]
    test = df[df["TX_DATETIME"] >= TEST_START]
    return Split(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))


# ---------------------------------------------------------------------------
# Système de règles de référence (« système historique », section 2.4)
# ---------------------------------------------------------------------------
# Règles d'expert, volontairement construites EN CONNAISSANCE des scénarios
# simulés : elles représentent un système à base de règles bien réglé, ce qui
# rend la comparaison avec le Machine Learning plutôt favorable aux règles.
RULES = {
    "R1 Montant supérieur à 220 €": lambda x: x["TX_AMOUNT"] > 220,
    "R2 Paiement en ligne depuis l'étranger": lambda x: (x["TX_IS_FOREIGN"] == 1) & (x["TX_IS_CNP"] == 1),
    "R3 Appareil nouveau (< 24 h)": lambda x: x["DEVICE_NEW_24H"] == 1,
    "R4 Au moins 2 transactions dans l'heure": lambda x: x["CUSTOMER_NB_TX_1H"] >= 2,
    "R5 Terminal signalé (fraude > 20 % sur 7 j)": lambda x: x["TERMINAL_RISK_7D"] > 0.2,
    "R6 Montant > 3 fois l'habitude": lambda x: x["CUSTOMER_AMOUNT_RATIO_30D"] > 3,
}


def rule_flags(x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({name: rule(x).astype("int8") for name, rule in RULES.items()})


def rule_score(x: pd.DataFrame) -> np.ndarray:
    """Nombre de règles déclenchées (0 à 6) : alerte si score >= k."""
    return rule_flags(x).sum(axis=1).to_numpy()


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def operating_point(y: np.ndarray, alert: np.ndarray, scenario: np.ndarray = None) -> dict:
    """Taux de détection (rappel), taux de faux positifs et précision d'une règle de décision."""
    y = np.asarray(y).astype(bool)
    alert = np.asarray(alert).astype(bool)
    tp = int((alert & y).sum())
    fp = int((alert & ~y).sum())
    res = {
        "alertes": int(alert.sum()),
        "fraudes_detectees": tp,
        "faux_positifs": fp,
        "rappel": tp / max(int(y.sum()), 1),
        "taux_faux_positifs": fp / max(int((~y).sum()), 1),
        "precision": tp / max(int(alert.sum()), 1),
    }
    if scenario is not None:
        for s in (1, 2, 3, 4):
            mask = np.asarray(scenario) == s
            res[f"rappel_scenario_{s}"] = float(alert[mask].mean()) if mask.any() else float("nan")
    return res


def threshold_for_fpr(y_val: np.ndarray, score_val: np.ndarray, target_fpr: float) -> float:
    """Seuil choisi SUR LA VALIDATION pour obtenir un taux de faux positifs donné."""
    legit_scores = np.sort(np.asarray(score_val)[np.asarray(y_val) == 0])[::-1]
    k = int(np.floor(target_fpr * len(legit_scores)))
    if k <= 0:
        return float(legit_scores[0]) + 1e-12
    return float(legit_scores[k - 1])


def threshold_for_recall(y_val: np.ndarray, score_val: np.ndarray, target_recall: float) -> float:
    """Seuil choisi SUR LA VALIDATION pour obtenir un taux de détection donné."""
    fraud_scores = np.sort(np.asarray(score_val)[np.asarray(y_val) == 1])[::-1]
    k = max(int(np.ceil(target_recall * len(fraud_scores))), 1)
    return float(fraud_scores[k - 1])


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    return {
        "auc_roc": float(roc_auc_score(y, score)),
        "auc_pr": float(average_precision_score(y, score)),
    }


def inference_latency_ms(predict_one, X: pd.DataFrame, n: int = 300) -> dict:
    """Latence de prédiction d'UNE transaction à la fois (ordre de grandeur, hors réseau)."""
    rows = [X.iloc[[i]] for i in np.random.default_rng(0).integers(0, len(X), n)]
    for r in rows[:20]:   # préchauffage
        predict_one(r)
    times = []
    for r in rows:
        t0 = time.perf_counter()
        predict_one(r)
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {"latence_p50_ms": float(np.percentile(times, 50)), "latence_p99_ms": float(np.percentile(times, 99))}


FEATURE_SETS = {
    "Transaction seule": FEATURE_GROUPS["transaction"],
    "+ Client": FEATURE_GROUPS["transaction"] + FEATURE_GROUPS["customer"],
    "+ Appareil": FEATURE_GROUPS["transaction"] + FEATURE_GROUPS["customer"] + FEATURE_GROUPS["device"],
    "+ Terminal (toutes)": FEATURES,
}
