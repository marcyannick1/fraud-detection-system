import pandas as pd
import requests
import streamlit as st

st.title("Détection de fraude bancaire")

from pathlib import Path

CSV = Path(__file__).resolve().parent.parent / "data" / "exemples_demo.csv"
df = pd.read_csv(CSV)
i = st.selectbox("Transaction", df.index)
ligne = df.loc[i]
features = ligne.drop("TX_FRAUD").to_dict()
st.dataframe(pd.DataFrame([features]).T.rename(columns={i: "valeur"}))

if st.button("Analyser"):
    r = requests.post("http://127.0.0.1:8000/predict", json=features, timeout=10)
    r.raise_for_status()
    res = r.json()
    st.metric("Score", f"{res['score']:.4f}")
    afficher = {"acceptation": st.success,
                "authentification": st.warning,
                "refus": st.error}
    afficher[res["decision"]](res["decision"].upper())
    st.caption("Vérité terrain : " + ("fraude" if ligne.TX_FRAUD == 1 else "légitime"))