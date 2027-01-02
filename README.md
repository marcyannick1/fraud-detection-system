# Détection de fraude bancaire

## Objectif
Scorer une transaction et décider : acceptation, 3DS ou refus.

## Méthode
- LightGBM, découpage train / validation / test
- Seuils choisis sur la validation (FPR 0,1 % et 0,5 %)
- Suivi et versions avec MLflow, API FastAPI, interface Streamlit

## Résultats
PR-AUC, recall et précision sur le test (à remplir)

## Lancer la démo
1. pip install -r requirements.txt
2. Exécuter les notebooks (crée le modèle, l'alias et les exemples)
3. uvicorn app.api:app
4. streamlit run app/demo.py

## Limites
- L'API attend des features déjà calculées
- Les scores ne sont pas des probabilités calibrées