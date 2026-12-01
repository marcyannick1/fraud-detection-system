"""
Générateur de transactions bancaires simulées pour le prototype de détection
de fraude en temps réel.

Logique inspirée du simulateur décrit dans :
    Y.-A. Le Borgne et G. Bontempi, "Reproducible Machine Learning for Credit
    Card Fraud Detection - Practical Handbook", ULB, 2021.

Transactions légitimes : les paiements en ligne sont réalisés depuis l'un des 1 ou 2
appareils habituels du client, sauf 1 % d'entre eux, réalisés depuis un appareil
inhabituel (ordinateur emprunté, nouveau navigateur...).

Scénarios de fraude :
    1. Montant anormal      : toute transaction > 220 EUR est frauduleuse
                              (cas "facile", détectable par une simple règle).
    2. Terminal compromis   : chaque jour, 2 terminaux sont compromis ; toutes
                              leurs transactions des 28 jours suivants sont
                              frauduleuses (équivalent skimming / site piraté).
    3. Carte compromise     : chaque jour, 3 clients voient leurs données volées ;
                              1/3 de leurs transactions des 14 jours suivants
                              sont frauduleuses, avec un montant multiplié par 5
                              (fraude CNP).
    4. Prise de contrôle    : chaque jour, un compte
       de compte (ATO)        est pris en main depuis un nouvel appareil ; rafale
                              de 3 à 6 paiements en ligne en moins de 10 minutes,
                              avec des montants volontairement SOUS le seuil de
                              220 EUR pour échapper à la règle du scénario 1.

Exemples :
    python -m src.generation.generate_transactions
    python -m src.generation.generate_transactions --customers 500 --terminals 1000 --days 30
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

FOREIGN_COUNTRIES = np.array(["ES", "IT", "DE", "BE", "GB", "US", "MA", "NG", "CN", "BR"])
SECONDS_PER_DAY = 86_400

# Part des paiements en ligne légitimes réalisés depuis un appareil inhabituel
# (ordinateur emprunté, nouveau navigateur...) : source réaliste de faux positifs.
LEGIT_NEW_DEVICE_RATE = 0.01

MERCHANT_CATEGORIES = np.array(["grocery", "restaurant", "fashion", "electronics", "travel", "gaming", "luxury"])
MERCHANT_WEIGHTS = np.array([0.30, 0.20, 0.15, 0.10, 0.08, 0.07, 0.10])
HIGH_RISK_CATEGORIES = ["electronics", "gaming", "luxury"]


# ---------------------------------------------------------------------------
# 1. Profils des clients et des terminaux
# ---------------------------------------------------------------------------
def generate_customers(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Chaque client a une position, un montant moyen et une fréquence d'achat."""
    customers = pd.DataFrame({
        "CUSTOMER_ID": np.arange(n),
        "x": rng.uniform(0, 100, n),
        "y": rng.uniform(0, 100, n),
        "mean_amount": rng.uniform(5, 100, n),
        "mean_nb_tx_per_day": rng.uniform(0, 4, n),
    })
    customers["std_amount"] = customers["mean_amount"] / 2
    customers["share_online"] = rng.uniform(0.1, 0.5, n)  # part de paiements en ligne
    customers["n_devices"] = rng.integers(1, 3, n)         # 1 ou 2 appareils habituels
    return customers


def generate_terminals(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Chaque terminal (commerçant) a une position géographique et, en mode enrichi, une catégorie."""
    terminals = pd.DataFrame({
        "TERMINAL_ID": np.arange(n),
        "x": rng.uniform(0, 100, n),
        "y": rng.uniform(0, 100, n),
    })
    terminals["MERCHANT_CATEGORY"] = rng.choice(MERCHANT_CATEGORIES, n, p=MERCHANT_WEIGHTS)
    return terminals


def nearby_terminals(customers: pd.DataFrame, terminals: pd.DataFrame, radius: float) -> list:
    """Un client n'utilise que les terminaux situés dans un rayon donné autour de lui."""
    term_xy = terminals[["x", "y"]].to_numpy()
    result = []
    for cx, cy in customers[["x", "y"]].to_numpy():
        dist = np.sqrt(((term_xy - np.array([cx, cy])) ** 2).sum(axis=1))
        result.append(np.where(dist < radius)[0])
    return result


# ---------------------------------------------------------------------------
# 2. Transactions légitimes
# ---------------------------------------------------------------------------
def generate_legit_transactions(customers, available, nb_days, rng, device_rng=None) -> pd.DataFrame:
    """device_rng : générateur aléatoire séparé pour les appareils inhabituels, afin que
    leur ajout ne modifie aucun autre tirage (et donc aucune autre statistique du jeu)."""
    chunks = []
    unusual = 0
    for row, terms in zip(customers.itertuples(index=False), available):
        if len(terms) == 0:
            continue
        nb_per_day = rng.poisson(row.mean_nb_tx_per_day, nb_days)
        if nb_per_day.sum() == 0:
            continue
        days = np.repeat(np.arange(nb_days), nb_per_day)

        # Heure de la journée : centrée sur midi, bornée à [0, 24h[
        secs = rng.normal(SECONDS_PER_DAY / 2, 20_000, len(days))
        keep = (secs > 0) & (secs < SECONDS_PER_DAY)
        days, secs = days[keep], secs[keep].astype(np.int64)
        n = len(days)
        if n == 0:
            continue

        amounts = rng.normal(row.mean_amount, row.std_amount, n)
        negative = amounts < 0
        amounts[negative] = rng.uniform(0, 2 * row.mean_amount, negative.sum())

        chunk = {
            "CUSTOMER_ID": np.full(n, row.CUSTOMER_ID),
            "TERMINAL_ID": rng.choice(terms, n),
            "TX_AMOUNT": np.round(amounts, 2),
            "TX_TIME_SECONDS": days * SECONDS_PER_DAY + secs,
            "TX_TIME_DAYS": days,
        }

        online = rng.random(n) < row.share_online
        chunk["TX_CHANNEL"] = np.where(online, "CNP", "CP")
        # 2 % de transactions légitimes à l'étranger (voyages)
        abroad = rng.random(n) < 0.02
        chunk["TX_COUNTRY"] = np.where(abroad, rng.choice(FOREIGN_COUNTRIES, n), "FR")
        # Appareil renseigné uniquement pour les paiements en ligne
        device_idx = rng.integers(0, row.n_devices, n)
        devices = np.array([f"C{row.CUSTOMER_ID}-D{d}" for d in device_idx], dtype=object)
        if device_rng is not None:
            unusual_mask = online & (device_rng.random(n) < LEGIT_NEW_DEVICE_RATE)
            k = int(unusual_mask.sum())
            devices[unusual_mask] = [f"C{row.CUSTOMER_ID}-X{unusual + i}" for i in range(k)]
            unusual += k
        devices[~online] = None
        chunk["DEVICE_ID"] = devices

        chunks.append(pd.DataFrame(chunk))

    return pd.concat(chunks, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Injection des scénarios de fraude
# ---------------------------------------------------------------------------
def add_frauds(tx, customers, terminals, nb_days, rng) -> pd.DataFrame:
    tx["TX_FRAUD"] = 0
    tx["TX_FRAUD_SCENARIO"] = 0

    # Scénario 1 : montant anormal
    mask = tx["TX_AMOUNT"] > 220
    tx.loc[mask, "TX_FRAUD"] = 1
    tx.loc[mask, "TX_FRAUD_SCENARIO"] = 1

    # Scénario 2 : terminaux compromis pendant 28 jours
    for day in range(nb_days):
        compromised = rng.choice(terminals["TERMINAL_ID"].to_numpy(), 2, replace=False)
        mask = (
            (tx["TX_TIME_DAYS"] >= day)
            & (tx["TX_TIME_DAYS"] < day + 28)
            & tx["TERMINAL_ID"].isin(compromised)
        )
        tx.loc[mask, "TX_FRAUD"] = 1
        tx.loc[mask, "TX_FRAUD_SCENARIO"] = 2

    # Scénario 3 : cartes compromises pendant 14 jours
    for day in range(nb_days):
        compromised = rng.choice(customers["CUSTOMER_ID"].to_numpy(), 3, replace=False)
        candidates = tx.index[
            (tx["TX_TIME_DAYS"] >= day)
            & (tx["TX_TIME_DAYS"] < day + 14)
            & tx["CUSTOMER_ID"].isin(compromised)
            & (tx["TX_FRAUD_SCENARIO"] != 3)
        ]
        k = len(candidates) // 3
        if k == 0:
            continue
        selected = rng.choice(candidates, k, replace=False)
        tx.loc[selected, "TX_AMOUNT"] = np.round(tx.loc[selected, "TX_AMOUNT"] * 5, 2)
        tx.loc[selected, "TX_FRAUD"] = 1
        tx.loc[selected, "TX_FRAUD_SCENARIO"] = 3

        # Le fraudeur paie en ligne, depuis son propre appareil, parfois depuis l'étranger
        tx.loc[selected, "TX_CHANNEL"] = "CNP"
        tx.loc[selected, "DEVICE_ID"] = [f"FRAUD-{day}-{i}" for i in range(k)]
        abroad = rng.random(k) < 0.5
        tx.loc[selected, "TX_COUNTRY"] = np.where(abroad, rng.choice(FOREIGN_COUNTRIES, k), "FR")

    # Scénario 4 : prise de contrôle de compte (ATO)
    ato_rows = []
    customer_ids = customers["CUSTOMER_ID"].to_numpy()
    terminal_ids = terminals["TERMINAL_ID"].to_numpy()
    risky_terminal_ids = terminals.loc[
        terminals["MERCHANT_CATEGORY"].isin(HIGH_RISK_CATEGORIES), "TERMINAL_ID"
    ].to_numpy()
    for day in range(nb_days):
        victim = rng.choice(customer_ids)
        start = day * SECONDS_PER_DAY + int(rng.integers(0, SECONDS_PER_DAY - 600))
        n = int(rng.integers(3, 7))
        offsets = np.sort(rng.integers(0, 600, n))  # rafale en moins de 10 minutes
        country = rng.choice(np.concatenate([["FR"], FOREIGN_COUNTRIES]))
        for off in offsets:
            ato_rows.append({
                "CUSTOMER_ID": victim,
                # 70 % des achats frauduleux chez des commerçants "revendables"
                "TERMINAL_ID": rng.choice(risky_terminal_ids if rng.random() < 0.7 else terminal_ids),
                "TX_AMOUNT": round(float(rng.uniform(80, 220)), 2),
                "TX_TIME_SECONDS": start + int(off),
                "TX_TIME_DAYS": day,
                "TX_CHANNEL": "CNP",
                "TX_COUNTRY": country,
                "DEVICE_ID": f"ATO-{day}",
                "TX_FRAUD": 1,
                "TX_FRAUD_SCENARIO": 4,
            })
    tx = pd.concat([tx, pd.DataFrame(ato_rows)], ignore_index=True)

    return tx


# ---------------------------------------------------------------------------
# 4. Mise en forme finale
# ---------------------------------------------------------------------------
def finalize(tx: pd.DataFrame, terminals: pd.DataFrame, start_date: str) -> pd.DataFrame:
    category = terminals.set_index("TERMINAL_ID")["MERCHANT_CATEGORY"]
    tx["MERCHANT_CATEGORY"] = tx["TERMINAL_ID"].map(category)
    tx = tx.sort_values("TX_TIME_SECONDS", kind="stable").reset_index(drop=True)
    tx.insert(0, "TRANSACTION_ID", np.arange(len(tx)))
    tx.insert(1, "TX_DATETIME", pd.Timestamp(start_date) + pd.to_timedelta(tx["TX_TIME_SECONDS"], unit="s"))

    columns = ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT"]

    columns += ["MERCHANT_CATEGORY", "TX_CHANNEL", "TX_COUNTRY", "DEVICE_ID"]
    columns += ["TX_TIME_SECONDS", "TX_TIME_DAYS", "TX_FRAUD", "TX_FRAUD_SCENARIO"]

    tx = tx[columns]
    tx = tx.astype({"CUSTOMER_ID": "int32", "TERMINAL_ID": "int32", "TX_TIME_DAYS": "int16",
                    "TX_FRAUD": "int8", "TX_FRAUD_SCENARIO": "int8"})
    return tx


def print_summary(tx: pd.DataFrame, elapsed: float) -> None:
    n = len(tx)
    n_fraud = int(tx["TX_FRAUD"].sum())
    print(f"\nTransactions générées : {n:,}".replace(",", " "))
    print(f"Période               : {tx['TX_DATETIME'].min()} -> {tx['TX_DATETIME'].max()}")
    print(f"Fraudes               : {n_fraud:,} ({100 * n_fraud / n:.3f} %)".replace(",", " "))
    labels = {1: "montant anormal", 2: "terminal compromis", 3: "carte compromise", 4: "prise de contrôle (ATO)"}
    for scenario, count in tx.loc[tx["TX_FRAUD"] == 1, "TX_FRAUD_SCENARIO"].value_counts().sort_index().items():
        print(f"  scénario {scenario} ({labels[scenario]:<24}) : {count:,}".replace(",", " "))
    print(f"Temps de génération   : {elapsed:.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Générateur de transactions bancaires simulées")
    parser.add_argument("--customers", type=int, default=5000)
    parser.add_argument("--terminals", type=int, default=10000)
    parser.add_argument("--days", type=int, default=183, help="durée simulée en jours")
    parser.add_argument("--start-date", default="2026-01-01")
    parser.add_argument("--radius", type=float, default=5.0, help="rayon d'achat autour du client")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None, help="fichier de sortie (.parquet ou .csv)")
    args = parser.parse_args()

    output = Path(args.output or f"data/raw/transactions.parquet")
    output.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    print("Génération des profils clients et terminaux...")
    customers = generate_customers(args.customers, rng)
    terminals = generate_terminals(args.terminals, rng)
    available = nearby_terminals(customers, terminals, args.radius)

    print("Génération des transactions légitimes...")
    device_rng = np.random.default_rng(args.seed + 1)
    tx = generate_legit_transactions(customers, available, args.days, rng, device_rng)

    print("Injection des scénarios de fraude...")
    tx = add_frauds(tx, customers, terminals, args.days, rng)
    tx = finalize(tx, terminals, args.start_date)

    if output.suffix == ".csv":
        tx.to_csv(output, index=False)
    else:
        tx.to_parquet(output, index=False)

    print_summary(tx, time.time() - t0)
    print(f"Fichier écrit         : {output}")


if __name__ == "__main__":
    main()
