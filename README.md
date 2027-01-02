# Détection de fraude bancaire

Système de scoring de transactions qui prend pour chaque paiement l’une de trois décisions : **acceptation**, **authentification** (3DS) ou **refus**.

Le projet couvre toute la chaîne : génération de données simulées, construction des features, entraînement d’un modèle LightGBM, suivi et versionnement avec MLflow, exposition par une API FastAPI et démonstration avec Streamlit.

## Résultats

Mesurés sur le jeu de test (à partir du 1er juin 2026, 313 595 transactions dont 2 970 fraudes), jamais utilisé pour choisir le modèle ou les seuils.

**PR-AUC : 0,793** · **ROC-AUC : 0,907**

| Niveau | Seuil | Précision | Rappel |
|---|---|---|---|
| Intervention (3DS ou refus) | 0,0292 | 59,5 % | 79,0 % |
| Refus | 0,2072 | 85,9 % | 76,2 % |

Les seuils sont choisis sur la validation en plafonnant le taux de faux positifs : 0,1 % pour le refus et 0,5 % pour l’authentification.

## Données

Les transactions sont **entièrement simulées** (environ 1,8 million sur six mois, 5 000 clients, 10 000 terminaux). Le simulateur s’inspire du *Reproducible Machine Learning for Credit Card Fraud Detection* de Le Borgne et Bontempi (ULB, 2021).

| Scénario de fraude | Description |
|---|---|
| Montant anormal | Toute transaction de plus de 220 € |
| Terminal compromis | Transactions frauduleuses sur un terminal pendant 28 jours |
| Carte compromise | Paiements à distance avec montants multipliés par 5 |
| Prise de contrôle de compte | Rafale de 3 à 6 paiements en moins de 10 minutes, sous 220 € |

## Méthode

**Features**

- Transaction : montant, nuit, week-end, paiement à distance, étranger, pays, canal, catégorie du commerçant
- Historique client : nombre et montant moyen sur 1, 7 et 30 jours, rafales sur 10 minutes et 1 heure, ratio au montant habituel
- Terminal : volume et taux de fraude sur 7, 30 et 90 jours, avec un **délai de 7 jours** sur les labels pour éviter d’utiliser une information pas encore connue
- Nouveauté : premier passage sur un terminal, appareil vu depuis moins de 24 h

**Découpage temporel**

| Période | Usage |
|---|---|
| Janvier à avril | Entraînement |
| Mai | Validation : hyperparamètres et seuils |
| Juin et début juillet | Test |

**Modèle** : LightGBM, comparé à un arbre de décision et à une forêt aléatoire, puis optimisé par recherche sur grille avec arrêt anticipé.

## Installation

Prérequis : Python 3.13 et Docker.

```bash
git clone https://github.com/marcyannick1/fraud-detection-system.git
cd fraud-detection-system

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install streamlit requests pyarrow jupyter matplotlib seaborn
```

## Utilisation

```bash
# 1. Démarrer MLflow (http://localhost:5001)
docker compose up -d mlflow

# 2. Générer les données
python -m src.generation.generate_transactions --output data/raw/transactions.csv

# 3. Exécuter notebooks/features.ipynb puis notebooks/training.ipynb
jupyter notebook

# 4. Démarrer l’API (http://localhost:8000/docs)
docker compose up -d --build api

# 5. Lancer la démo
streamlit run src/demo.py
```

Le notebook d’entraînement enregistre le modèle `detection_fraude` et lui attribue l’alias `champion`, que l’API charge au démarrage.

## API

`POST /predict` reçoit un objet JSON contenant toutes les features du modèle et renvoie :

```json
{ "score": 0.0013, "decision": "acceptation" }
```

Une feature manquante provoque une erreur `422` qui en donne la liste. Des exemples de transactions sont disponibles dans `data/exemples_demo.csv`.

## Structure

```text
├── data/                 # données et exemples de démo
├── notebooks/            # features.ipynb, training.ipynb
├── src/
│   ├── api/              # API FastAPI et Dockerfile
│   ├── generation/       # simulateur de transactions
│   └── demo.py           # interface Streamlit
├── docker-compose.yml    # MLflow et API
└── requirements.txt
```

## Limites

- Les performances portent sur des données simulées et ne préjugent pas des résultats sur des transactions réelles.
- L’API attend des features déjà calculées : il n’y a pas de calcul en temps réel.
- Les scores ne sont pas des probabilités calibrées.