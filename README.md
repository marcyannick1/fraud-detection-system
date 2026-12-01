# Détection de fraude bancaire en temps réel – prototype

Prototype réalisé dans le cadre du mémoire de recherche EISI
« Machine Learning & Prévention de la fraude bancaire ».

> **Problématique :** dans quelle mesure les algorithmes de Machine Learning
> permettent-ils d'améliorer le taux de détection des fraudes sans augmenter
> excessivement les faux positifs affectant l'expérience client ?

## Démarrage rapide (démonstration complète)

Prérequis : Docker Desktop **ouvert**, environnement Python installé
(`python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`).

```bash
./scripts/demo.sh            # 50 transactions/s, 20 000 transactions
./scripts/demo.sh 100 30000  # 100 transactions/s, 30 000 transactions
```

Le script démarre Kafka et Redis, le processeur de flux, le service de scoring
et le tableau de bord (ouvert automatiquement sur http://localhost:8501), puis
rejoue les transactions de juin. Ctrl+C arrête tout ; journaux dans `logs/`.
Pour montrer le mode dégradé, dans un autre terminal :
`docker compose stop redis`, puis `docker compose start redis`.

## Principe

Des transactions simulées arrivent en flux (Kafka). Pour chacune, un service de
scoring lit l'historique du client dans un feature store (Redis), exécute un
modèle (LightGBM) et renvoie une décision en quelques millisecondes :
**accepter**, **authentification forte (3DS)** ou **refuser**. En parallèle, les
agrégats comportementaux sont mis à jour pour la transaction suivante.

## Structure

```
fraud-detection-system/
├── docker-compose.yml     # Kafka, Kafka UI, Redis, RedisInsight
├── requirements.txt
├── data/
│   ├── raw/               # transactions générées (non versionnées)
│   └── processed/         # jeux avec variables calculées
├── src/
│   ├── generation/        # étape 1 : simulateur de transactions
│   ├── features/          # étape 2 : agrégats glissants hors ligne
│   ├── training/          # étape 3 : entraînement et comparaison des modèles
│   ├── streaming/         # étape 4 : producteur, processeur de flux, feature store Redis
│   ├── scoring/           # étape 5 : export ONNX, API FastAPI de scoring, mode dégradé
│   └── monitoring/        # étape 7 : tableau de bord
├── tests/                 # tests automatiques (fuite d'information, concordance, API)
├── load_tests/            # étape 6 : tests de charge
├── notebooks/             # exploration et graphiques pour le mémoire
├── models/                # modèles entraînés (non versionnés)
└── docs/journal.md        # journal de bord (matière du « Bilan et perspectives »)
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

**1. Générer le jeu de données** (≈ 1,8 million de transactions, 6 mois)

```bash
python -m src.generation.generate_transactions --enriched
# test rapide :
python -m src.generation.generate_transactions --enriched --customers 500 --terminals 1000 --days 30
```

**2. Calculer les variables comportementales** (≈ 20 s)

```bash
python -m src.features.build_features
# -> data/processed/features_enriched.parquet (30 variables)
python -m tests.test_features        # vérifie l'absence de fuite d'information
```

**3. Entraîner et comparer les modèles** (≈ 10 min)

```bash
python -m src.training.train_models          # version complète
python -m src.training.train_models --quick  # test rapide (≈ 1 min)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # facultatif : suivi des essais
```

Résultats dans `reports/step3/`, modèle retenu dans `models/lightgbm.txt`.

**4. Lancer l'infrastructure**

```bash
docker compose up -d
```

- Kafka UI : http://localhost:8080 (topics `transactions`, `fraud_labels`, `decisions`)
- RedisInsight : http://localhost:5540 (connexion `redis:6379`)

**5. Pipeline temps réel** (Kafka → processeur de flux → Redis)

```bash
python -m src.streaming.admin --reset-topics          # topics vides
# terminal 1 : processeur (état initialisé avec l'historique antérieur au 1er juin)
python -m src.streaming.processor --reset --bootstrap 2026-06-01 --dump data/processed/online_features.parquet
# terminal 2 : rejeu de juin, 1 heure simulée par seconde (≈ 13 min)
python -m src.streaming.producer --start 2026-06-01 --speed 3600
# une fois le processeur arrêté (Ctrl+C ou 60 s sans message) :
python -m src.streaming.check_parity                   # concordance en ligne / hors ligne
```

Sans Docker (topics simulés en mémoire) : `python -m src.streaming.replay`
(Redis local) ou `python -m src.streaming.replay --fake-redis` (aucun service).
Tests : `python -m tests.test_streaming`.

**6. Service de scoring** (export ONNX, API FastAPI, décisions dans Kafka)

```bash
python -m src.scoring.export_onnx       # -> models/lightgbm.onnx + models/decision_policy.json
python -m tests.test_scoring            # tests de l'API (sans aucun service)

# circuit complet de la figure 2 (4 terminaux, après docker compose up -d) :
python -m src.streaming.admin --reset-topics
python -m src.streaming.processor --reset --bootstrap 2026-06-01             # terminal 1
PUBLISH_DECISIONS=kafka uvicorn src.scoring.app:app --port 8000              # terminal 2
python -m src.streaming.producer --rate 50 --limit 20000 \
       --score-url http://localhost:8000                                     # terminal 3
curl localhost:8000/stats                                                    # terminal 4
```

- Documentation interactive de l'API : http://localhost:8000/docs
- Décisions publiées : topic `decisions` dans Kafka UI ; décisions reçues par le
  producteur : `reports/step5/decisions_rejeu.parquet`.
- Banc de mesure sans Kafka (le banc met lui-même l'état à jour, sans retard) :
  `python -m src.scoring.benchmark --limit 50000` (API lancée sur le port 8000).
- Mode dégradé : arrêter Redis (`docker compose stop redis`) pendant le rejeu ;
  les réponses passent en `"MODE": "degrade"` puis reviennent au modèle au
  redémarrage de Redis (`docker compose start redis`).

**7. Évaluation du système** (chapitre 6)

```bash
python -m src.evaluation.evaluate          # 6.1, 6.3, 6.4 -> reports/step6/, reports/figures/
python -m src.evaluation.staleness         # 6.2 : effet d'un retard du processeur de flux (Redis local)

# 6.2 : tests de charge (Redis initialisé, par ex. : python -m src.scoring.benchmark --limit 1000)
uvicorn src.scoring.app:app --port 8000 &
python -m load_tests.load_test --rates 50,100,200,300,400 --name 1_instance
uvicorn src.scoring.app:app --port 8001 &   # passage à l'échelle : 2 instances, réparties à tour de rôle
python -m load_tests.load_test --url http://127.0.0.1:8000,http://127.0.0.1:8001 --rates 200,400,600 --name 2_instances
```

**8. Tableau de bord** (supervision et démonstration)

```bash
streamlit run src/monitoring/dashboard.py   # http://localhost:8501
```

Onglets : *Temps réel* (état du service, décisions par seconde, latences, mode
dégradé, décisions du topic `decisions`), *Évaluation* (règles contre Machine
Learning), *Seuil de décision* (curseurs de seuil : fraudes détectées, clients
gênés, coût). Démo : lancer le rejeu avec `--score-url`, arrêter puis relancer
Redis pour montrer le passage en mode dégradé et le retour automatique.

**Détail des transactions.** Dans l'onglet *Temps réel*, un clic sur une ligne
du tableau des dernières transactions ouvre sa fiche (« Figer la liste » arrête
le défilement). Dans l'onglet *Seuil de décision*, l'explorateur liste les
fausses alertes, les fraudes manquées ou interceptées avec les seuils choisis.
La fiche affiche la transaction, ses 30 variables, la vérité terrain et
l'explication du score : contribution de chaque variable (valeurs de Shapley,
TreeSHAP, calculées sur `models/lightgbm.txt`, voir `src/monitoring/explain.py`).
Le service publie désormais dans le topic `decisions` la transaction et les
variables lues dans Redis au moment de la décision.

## Feuille de route

| Étape | Contenu | Section du mémoire | État |
|---|---|---|---|
| 0 | Structure du projet, infrastructure Docker | – | ✅ |
| 1 | Générateur de transactions (4 scénarios de fraude) | 5.1 | ✅ |
| 2 | Variables comportementales hors ligne | 5.3 | ✅ |
| 3 | Entraînement et comparaison des modèles, ablation | 5.4, 6.1 | ✅ |
| 4 | Pipeline temps réel Kafka → Redis | 5.2 | ✅ |
| 5 | Service de scoring FastAPI + ONNX + mode dégradé | 5.5 | ✅ |
| 6 | Évaluation, latence sous charge, retard du processeur, seuils, coût, impact client | 6.1 à 6.4 | ✅ |
| 7 | Tableau de bord de supervision et de démonstration (dérive : à venir) | 4.3.1, oral | 🟡 |

## Jeu de données

Logique inspirée du simulateur de Le Borgne & Bontempi (*Reproducible Machine
Learning for Credit Card Fraud Detection – Practical Handbook*, ULB, 2021),
étendue avec le canal, le pays, l'appareil, la catégorie du commerçant et un
scénario de prise de contrôle de compte.

Deux fichiers peuvent se trouver dans `data/raw/` :

| Fichier | Rôle | Commande |
|---|---|---|
| `transactions_enriched.parquet` | **Jeu utilisé par tout le projet** (variables, entraînement, temps réel, scoring) : 4 scénarios, canal, pays, appareil, catégorie de commerçant | `python -m src.generation.generate_transactions --enriched` |
| `transactions.parquet` | **Version de référence**, non utilisée par la suite : reproduction fidèle du simulateur de Le Borgne & Bontempi (3 scénarios, sans canal, pays, appareil ni catégorie). Elle montre que le générateur reproduit le simulateur d'origine avant de l'étendre. | `python -m src.generation.generate_transactions` |

| Scénario | Description |
|---|---|
| 1 – Montant anormal | Toute transaction > 220 € (détectable par une règle) |
| 2 – Terminal compromis | 2 terminaux par jour, frauduleux pendant 28 jours |
| 3 – Carte compromise | 3 clients par jour, 1/3 de leurs transactions sur 14 jours, montant × 5 |
| 4 – Prise de contrôle (ATO) | Rafale de 3 à 6 paiements en ligne en < 10 min, nouvel appareil, montants < 220 € |

Côté transactions légitimes, 2 % sont réalisées à l'étranger et 1 % des paiements
en ligne depuis un appareil inhabituel : ce sont les sources de faux positifs.

## Variables calculées (étape 2)

Toutes les variables n'utilisent que la transaction courante et les transactions
**strictement antérieures** (vérifié par `tests/test_features.py`).

| Famille | Variables | Scénario visé |
|---|---|---|
| Transaction (12) | `TX_AMOUNT`, `TX_DURING_NIGHT`, `TX_DURING_WEEKEND`, `TX_IS_CNP`, `TX_IS_FOREIGN`, `MERCHANT_*` (7 catégories) | 1 |
| Client (11) | `CUSTOMER_NB_TX_{1,7,30}D`, `CUSTOMER_AVG_AMOUNT_{1,7,30}D`, `CUSTOMER_AMOUNT_RATIO_30D`, `CUSTOMER_NB_TX_{10MIN,1H}`, `CUSTOMER_SECONDS_SINCE_LAST_TX`, `CUSTOMER_NEW_TERMINAL` | 3, 4 |
| Appareil (1) | `DEVICE_NEW_24H` | 3, 4 |
| Terminal (6) | `TERMINAL_NB_TX_{1,7,30}D`, `TERMINAL_RISK_{1,7,30}D` (délai d'étiquetage de 7 jours) | 2 |

Exclues : `DEVICE_ID` brut et `TX_FRAUD_SCENARIO` (fuite d'information), identifiants.

## Résultats de l'étape 3 (ensemble de test, juin 2026)

Seuils fixés sur la validation (mai), puis appliqués tels quels au test.

| | Taux de détection | Taux de faux positifs | Faux positifs |
|---|---|---|---|
| Règles (≥ 1 règle) | 80,1 % | 2,44 % | 7 571 |
| LightGBM, même taux de détection | 80,8 % | **0,59 %** | **1 822** |
| Règles (≥ 2 règles) | 29,2 % | 0,03 % | 78 |
| LightGBM, même taux de faux positifs | **71,4 %** | 0,04 % | 115 |

| Modèle | AUC-PR | Détection à 0,5 % de FP | Latence (1 transaction) |
|---|---|---|---|
| Règles | 0,407 | – | – |
| Régression logistique | 0,742 | 76,2 % | 1,0 ms |
| Forêt aléatoire | 0,801 | 80,1 % | 23,9 ms |
| **LightGBM (retenu)** | **0,801** | **80,5 %** | **0,9 ms** |

## Résultats de l'étape 4 (rejeu de juin, topics simulés, Redis local)

| Mesure | Valeur |
|---|---|
| Transactions rejouées | 313 595 (+ 2 957 contestations) |
| Concordance des 30 variables en ligne / hors ligne | **100 %** |
| Lecture + mise à jour du feature store (p50 / p95 / p99) | 0,69 / 1,24 / 1,57 ms |
| Débit d'un processeur unique | ≈ 1 330 transactions / s |

## Résultats de l'étape 6 (ensemble de test, juin 2026)

| Mesure | Règles (≥ 1) | LightGBM (politique déployée) |
|---|---|---|
| Fraudes détectées (refus + authentification) | 80,1 % | 80,5 % |
| Transactions légitimes en alerte | 2,44 % (7 571) | 0,52 % (1 604) |
| Précision des alertes | 23,9 % | 59,9 % |
| Précision des 50 alertes les plus risquées par jour | 61,4 % | 99,5 % |
| Clients légitimes gênés au moins une fois dans le mois | 62,4 % | 24,7 % (6,7 % refusés) |
| Coût total, fausse alerte à 10 € (fraude manquée + fausses alertes) | 107 674 € | 41 241 € (seuil optimisé) |

| Charge (même machine à 2 cœurs que le générateur de charge) | 1 instance | 2 instances |
|---|---|---|
| Débit tenu, p99 < 50 ms | 250 req/s (p99 14 ms) | 300 req/s (p99 8 ms) |
| Saturation | ≈ 280 req/s | ≈ 400 req/s |

Retard du processeur de flux : jusqu'à 1 minute, aucune fraude n'échappe au
modèle ; avec 5 minutes de retard, 1 prise de contrôle sur 31 n'est plus
interceptée (variables de vélocité sous-estimées).

## Résultats de l'étape 5 (service de scoring, Redis local, période de test complète)

| Mesure | Valeur |
|---|---|
| Export ONNX : écart de score maximal avec LightGBM | 2 × 10⁻⁷ (aucune décision différente) |
| Transactions soumises à l'API (HTTP, une à la fois) | 313 595 |
| Scores et décisions identiques à l'évaluation hors ligne | **100 %** |
| Latence serveur (p50 / p95 / p99) | 0,95 / 1,49 / 1,74 ms |
| dont lecture des variables / modèle ONNX (p99) | 1,61 ms / 0,15 ms |
| Latence vue du client, HTTP compris (p50 / p95 / p99) | 2,90 / 3,83 / 4,81 ms |
| Mode dégradé, Redis arrêté : latence serveur p99 | 0,10 ms (coupe-circuit) |

Politique de décision (seuils fixés sur la validation) : refus si le score
correspond à 0,1 % de faux positifs, authentification forte à 0,5 %.

| Sur le test | Accepter | Authentifier | Refuser |
|---|---|---|---|
| Transactions légitimes | 99,48 % | 0,40 % | 0,12 % |
| Fraudes | 19,46 % | 3,97 % | 76,57 % |
| Fraudes, mode dégradé (règles R1, R2) | 68,65 % | 31,35 % | – |
| Légitimes, mode dégradé | 99,41 % | 0,59 % | – |
