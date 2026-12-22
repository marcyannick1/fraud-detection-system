"""
Étape 3 – Entraînement, sélection et comparaison des modèles.

Expériences (toutes sur le découpage temporel de la section 5.1) :
    1. Sélection des hyperparamètres sur la validation (mai) :
       régression logistique, forêt aléatoire, LightGBM
    2. Traitement du déséquilibre des classes (LightGBM) :
       aucun, pondération des coûts, sous-échantillonnage, SMOTE
    3. Démarrage à froid : entraînement avec ou sans le mois de janvier
    4. Comparaison finale sur le test (juin) avec le système de règles :
       - taux de détection à taux de faux positifs ÉGAL à celui des règles
       - taux de faux positifs à taux de détection ÉGAL à celui des règles
       - taux de détection par scénario, latence d'inférence
    5. Ablation : apport de chaque famille de variables comportementales

Les seuils de décision sont TOUJOURS choisis sur la validation, puis appliqués
tels quels au test : le test n'est jamais utilisé pour régler quoi que ce soit.

Utilisation :
    python -m src.training.train_models            (≈ 10 min)
    python -m src.training.train_models --quick    (test rapide, ≈ 1 min)
Résultats : reports/step3/ ; modèles : models/
"""

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import FEATURES
from src.training.common import (
    FEATURE_SETS, RULES, SCENARIO, TARGET, inference_latency_ms, load_split,
    operating_point, ranking_metrics, rule_flags, rule_score,
    threshold_for_fpr, threshold_for_recall,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
SEED = 42
REPORTS = Path("reports/step3")
MODELS = Path("models")


# ---------------------------------------------------------------------------
# Suivi des expériences (MLflow)
# ---------------------------------------------------------------------------
class Tracker:
    def __init__(self, enabled: bool):
        self.mlflow = None
        if not enabled:
            return
        try:
            import mlflow
        except ImportError:
            print("  (MLflow non installé : suivi des expériences désactivé)")
            return
        # Base SQLite (recommandée par MLflow 3), sinon repli sur le stockage fichier
        for uri in ("sqlite:///mlflow.db", f"file://{Path('mlruns').resolve()}"):
            try:
                if uri.startswith("file"):
                    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
                mlflow.set_tracking_uri(uri)
                mlflow.set_experiment("fraud-detection-step3")
                self.mlflow = mlflow
                print(f"  Suivi MLflow : {uri}  (interface : mlflow ui --backend-store-uri {uri})")
                return
            except Exception:
                continue
        print("  (MLflow indisponible : suivi des expériences désactivé)")

    def log(self, name: str, params: dict, metrics: dict):
        if self.mlflow is None:
            return
        with self.mlflow.start_run(run_name=name):
            self.mlflow.log_params({k: str(v) for k, v in params.items()})
            # MLflow n'accepte pas « @ » ni « % » dans les noms de métriques (ex. rappel@fpr0.1%)
            safe = lambda k: k.replace("@", "_").replace("%", "pct")
            self.mlflow.log_metrics({safe(k): float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and np.isfinite(v)})


# ---------------------------------------------------------------------------
# Modèles
# ---------------------------------------------------------------------------
def make_logreg(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def make_rf(max_depth: int, n_estimators: int):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=5,
                                  n_jobs=-1, random_state=SEED)


def make_lgb(num_leaves: int, n_estimators: int, scale_pos_weight: float = 1.0):
    return lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, num_leaves=num_leaves,
                              min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              scale_pos_weight=scale_pos_weight, random_state=SEED, verbose=-1)


def fit(model, X, y, X_val=None, y_val=None):
    """Entraîne ; pour LightGBM, arrêt anticipé sur la validation (AUC-PR)."""
    if isinstance(model, lgb.LGBMClassifier) and X_val is not None:
        model.fit(X, y, eval_set=[(X_val, y_val)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model.fit(X, y)
    return model


def scores(model, X):
    return model.predict_proba(X)[:, 1]


def resample(X, y, method: str):
    if method in ("aucun", "ponderation"):
        return X, y
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    sampler = (RandomUnderSampler(sampling_strategy=0.1, random_state=SEED) if method == "sous-echantillonnage"
               else SMOTE(sampling_strategy=0.1, random_state=SEED))
    return sampler.fit_resample(X, y)


def summarize(name: str, y_val, s_val, y_test, s_test, sc_test) -> dict:
    row = {"modele": name, **{f"val_{k}": v for k, v in ranking_metrics(y_val, s_val).items()},
           **{f"test_{k}": v for k, v in ranking_metrics(y_test, s_test).items()}}
    for fpr in (0.001, 0.005, 0.01):
        thr = threshold_for_fpr(y_val, s_val, fpr)
        op = operating_point(y_test, s_test >= thr, sc_test)
        row[f"rappel@fpr{fpr:.1%}"] = op["rappel"]
        row[f"fpr_reel@fpr{fpr:.1%}"] = op["taux_faux_positifs"]
    return row


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Étape 3 : entraînement et comparaison des modèles")
    parser.add_argument("--quick", action="store_true", help="version réduite pour tester le script")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    t_start = time.time()
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(enabled=not args.no_mlflow)

    rf_trees = 30 if args.quick else 100
    lgb_trees = 300 if args.quick else 3000

    print("Chargement des données...")
    split = load_split()
    if args.quick:   # 20 % des clients, pour un test rapide
        keep = lambda d: d[d["CUSTOMER_ID"] % 5 == 0].reset_index(drop=True)
        split.train, split.val, split.test = keep(split.train), keep(split.val), keep(split.test)
    tr, va, te = split.train, split.val, split.test
    y_tr, y_va, y_te = tr[TARGET].to_numpy(), va[TARGET].to_numpy(), te[TARGET].to_numpy()
    sc_va, sc_te = va[SCENARIO].to_numpy(), te[SCENARIO].to_numpy()
    print(f"  entraînement {len(tr):,} | validation {len(va):,} | test {len(te):,}".replace(",", " "))

    # ------------------------------------------------------------------ 1
    print("\n[1/5] Sélection des hyperparamètres (validation)")
    grid = (
        [("Régression logistique", {"C": C}, lambda C=C: make_logreg(C)) for C in (0.1, 1.0)]
        + [("Forêt aléatoire", {"max_depth": d}, lambda d=d: make_rf(d, rf_trees)) for d in (10, 16)]
        + [("LightGBM", {"num_leaves": n}, lambda n=n: make_lgb(n, lgb_trees)) for n in (15, 31, 63)]
    )
    selection, best = [], {}
    for family, params, factory in grid:
        t0 = time.time()
        model = fit(factory(), tr[FEATURES], y_tr, va[FEATURES], y_va)
        s = scores(model, va[FEATURES])
        m = ranking_metrics(y_va, s)
        extra = {"n_arbres": model.best_iteration_} if isinstance(model, lgb.LGBMClassifier) else {}
        row = {"famille": family, **params, **extra, **{f"val_{k}": v for k, v in m.items()},
               "duree_s": time.time() - t0}
        selection.append(row)
        tracker.log(f"selection-{family}", {**params, **extra}, m)
        print(f"  {family:<22} {params} -> AUC-PR {m['auc_pr']:.4f} ({row['duree_s']:.0f} s)")
        if family not in best or m["auc_pr"] > best[family]["auc_pr"]:
            best[family] = {"params": {**params, **extra}, "auc_pr": m["auc_pr"], "factory": factory}
    pd.DataFrame(selection).to_csv(REPORTS / "1_selection_hyperparametres.csv", index=False)
    lgb_leaves = best["LightGBM"]["params"]["num_leaves"]
    lgb_n = best["LightGBM"]["params"]["n_arbres"]

    # ------------------------------------------------------------------ 2
    print("\n[2/5] Déséquilibre des classes (LightGBM, validation)")
    ratio = (y_tr == 0).sum() / (y_tr == 1).sum()
    imbalance = []
    for method in ("aucun", "ponderation", "sous-echantillonnage", "smote"):
        t0 = time.time()
        X_res, y_res = resample(tr[FEATURES], y_tr, method)
        model = make_lgb(lgb_leaves, lgb_n, scale_pos_weight=ratio if method == "ponderation" else 1.0)
        model.fit(X_res, y_res)
        s = scores(model, va[FEATURES])
        m = ranking_metrics(y_va, s)
        thr = threshold_for_fpr(y_va, s, 0.005)
        rec = operating_point(y_va, s >= thr)["rappel"]
        imbalance.append({"methode": method, "taille_entrainement": len(y_res), "part_fraude": float(np.mean(y_res)),
                          **{f"val_{k}": v for k, v in m.items()}, "val_rappel@fpr0.5%": rec, "duree_s": time.time() - t0})
        tracker.log(f"desequilibre-{method}", {"methode": method}, {**m, "rappel_fpr05": rec})
        print(f"  {method:<22} AUC-PR {m['auc_pr']:.4f} | rappel à 0,5 % de FP {rec:.3f} ({time.time() - t0:.0f} s)")
    pd.DataFrame(imbalance).to_csv(REPORTS / "2_desequilibre_classes.csv", index=False)

    # ------------------------------------------------------------------ 3
    print("\n[3/5] Démarrage à froid (LightGBM, validation)")
    warm = load_split(drop_warmup=True).train
    if args.quick:
        warm = warm[warm["CUSTOMER_ID"] % 5 == 0]
    coldstart = []
    for label, data in (("Janvier inclus", tr), ("Janvier exclu", warm)):
        model = make_lgb(lgb_leaves, lgb_n).fit(data[FEATURES], data[TARGET])
        m = ranking_metrics(y_va, scores(model, va[FEATURES]))
        coldstart.append({"entrainement": label, "transactions": len(data), **{f"val_{k}": v for k, v in m.items()}})
        print(f"  {label:<22} AUC-PR {m['auc_pr']:.4f}")
    pd.DataFrame(coldstart).to_csv(REPORTS / "3_demarrage_a_froid.csv", index=False)
    drop_january = coldstart[1]["val_auc_pr"] > coldstart[0]["val_auc_pr"]
    train_final = warm.reset_index(drop=True) if drop_january else tr
    print(f"  -> retenu : {'janvier exclu' if drop_january else 'janvier inclus'}")

    # ------------------------------------------------------------------ 4
    print("\n[4/5] Comparaison finale sur le test (seuils fixés sur la validation)")
    X_fin, y_fin = train_final[FEATURES], train_final[TARGET].to_numpy()
    final_models = {
        "Régression logistique": make_logreg(best["Régression logistique"]["params"]["C"]),
        "Forêt aléatoire": make_rf(best["Forêt aléatoire"]["params"]["max_depth"], rf_trees),
        "LightGBM": make_lgb(lgb_leaves, lgb_n),
    }
    s_val, s_test = {}, {}
    for name, model in final_models.items():
        t0 = time.time()
        model.fit(X_fin, y_fin)
        s_val[name], s_test[name] = scores(model, va[FEATURES]), scores(model, te[FEATURES])
        print(f"  {name:<22} entraîné en {time.time() - t0:.0f} s")

    # Système de règles : points de fonctionnement « au moins k règles »
    r_val, r_test = rule_score(va), rule_score(te)
    comparison = []
    for k in (1, 2):
        op_val = operating_point(y_va, r_val >= k)
        op_test = operating_point(y_te, r_test >= k, sc_te)
        comparison.append({"methode": f"Règles (≥ {k} règle{'s' if k > 1 else ''})", "critere": "référence", **op_test})
        for name in final_models:
            thr = threshold_for_fpr(y_va, s_val[name], op_val["taux_faux_positifs"])
            comparison.append({"methode": name, "critere": f"même taux de FP que règles ≥ {k}",
                               **operating_point(y_te, s_test[name] >= thr, sc_te)})
            thr = threshold_for_recall(y_va, s_val[name], op_val["rappel"])
            comparison.append({"methode": name, "critere": f"même taux de détection que règles ≥ {k}",
                               **operating_point(y_te, s_test[name] >= thr, sc_te)})
    comp = pd.DataFrame(comparison)
    comp.to_csv(REPORTS / "4_comparaison_regles_vs_ml.csv", index=False)

    ranking = []
    for name, model in final_models.items():
        row = summarize(name, y_va, s_val[name], y_te, s_test[name], sc_te)
        row.update(inference_latency_ms(lambda r, m=model: m.predict_proba(r), te[FEATURES]))
        ranking.append(row)
        tracker.log(f"final-{name}", {"modele": name}, row)
    row = {"modele": "Règles (nombre de règles déclenchées)",
           **{f"val_{k}": v for k, v in ranking_metrics(y_va, r_val).items()},
           **{f"test_{k}": v for k, v in ranking_metrics(y_te, r_test).items()}}
    ranking.append(row)
    rank = pd.DataFrame(ranking)
    rank.to_csv(REPORTS / "4_metriques_classement_test.csv", index=False)

    flags = rule_flags(te)
    rules_detail = pd.DataFrame([{"regle": r, **operating_point(y_te, flags[r].to_numpy(), sc_te)} for r in RULES])
    rules_detail.to_csv(REPORTS / "4_detail_regles_test.csv", index=False)

    # ------------------------------------------------------------------ 5
    print("\n[5/5] Ablation des familles de variables (LightGBM, test)")
    ablation = []
    for label, cols in FEATURE_SETS.items():
        model = fit(make_lgb(lgb_leaves, lgb_trees), train_final[cols], y_fin, va[cols], y_va)
        sv, st = scores(model, va[cols]), scores(model, te[cols])
        thr = threshold_for_fpr(y_va, sv, 0.005)
        op = operating_point(y_te, st >= thr, sc_te)
        ablation.append({"variables": label, "nombre": len(cols), **{f"test_{k}": v for k, v in ranking_metrics(y_te, st).items()},
                         "rappel@fpr0.5%": op["rappel"], **{k: v for k, v in op.items() if k.startswith("rappel_scenario")}})
        print(f"  {label:<22} ({len(cols):>2} var.) AUC-PR {ablation[-1]['test_auc_pr']:.4f} | rappel à 0,5 % de FP {op['rappel']:.3f}")
    pd.DataFrame(ablation).to_csv(REPORTS / "5_ablation_variables.csv", index=False)

    # ------------------------------------------------------------------ sauvegarde
    final_models["LightGBM"].booster_.save_model(str(MODELS / "lightgbm.txt"))
    joblib.dump(final_models["Régression logistique"], MODELS / "logistic_regression.joblib")
    importances = pd.Series(final_models["LightGBM"].booster_.feature_importance("gain"), index=FEATURES)
    (importances / importances.sum()).sort_values(ascending=False).rename("importance_gain").to_csv(REPORTS / "6_importance_variables.csv")
    card = {
        "modele_retenu": "LightGBM",
        "variables": FEATURES,
        "hyperparametres": {"num_leaves": lgb_leaves, "n_estimators": lgb_n, "learning_rate": 0.05},
        "entrainement": "février-avril" if drop_january else "janvier-avril",
        "seuils_valides": {f"fpr_{f}": threshold_for_fpr(y_va, s_val["LightGBM"], f) for f in (0.001, 0.005, 0.01)},
        "metriques_test": {k: v for k, v in rank.iloc[2].to_dict().items() if k != "modele"},
    }
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------------ résumé
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n=== Métriques de classement (test) ===")
    print(rank[["modele", "test_auc_roc", "test_auc_pr", "rappel@fpr0.1%", "rappel@fpr0.5%", "rappel@fpr1.0%",
                "latence_p50_ms"]].round(4).to_string(index=False))
    print("\n=== Règles contre Machine Learning (test) ===")
    cols = ["methode", "critere", "rappel", "taux_faux_positifs", "precision", "faux_positifs",
            "rappel_scenario_1", "rappel_scenario_2", "rappel_scenario_3", "rappel_scenario_4"]
    print(comp[cols].round(4).to_string(index=False))
    print(f"\nDurée totale : {(time.time() - t_start) / 60:.1f} min — résultats dans {REPORTS}/")


if __name__ == "__main__":
    main()
