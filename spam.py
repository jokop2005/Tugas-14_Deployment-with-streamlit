import os
import pickle
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ==========================
# TRAIN MODEL (jika belum ada)
# ==========================

if not os.path.exists("model.pkl") or not os.path.exists("vectorizer.pkl"):

    # Membaca dataset
    df = pd.read_csv(
        "SMSSpamCollection/SMSSpamCollection",
        sep="\t",
        names=["label", "message"]
    )

    # Membuat vectorizer
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["message"])

    # Label
    y = df["label"]

    # Training model
    model = MultinomialNB()
    model.fit(X, y)

    # Simpan model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

# ==========================
# LOAD MODEL
# ==========================

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# ==========================
# STREAMLIT APP
# ==========================

st.set_page_config(page_title="Spam Detection", page_icon="📩")

st.title("📩 Spam Message Detection")
st.write("Masukkan pesan SMS untuk mengetahui apakah termasuk Spam atau Ham.")

message = st.text_area("Masukkan Pesan")

if st.button("Prediksi"):

    if message.strip() == "":
        st.warning("Silakan masukkan pesan terlebih dahulu.")
    else:
        data = vectorizer.transform([message])
        prediction = model.predict(data)[0]

        if prediction == "spam":
            st.error("🚨 Hasil: SPAM")
        else:
            st.success("✅ Hasil: HAM (Bukan Spam)")