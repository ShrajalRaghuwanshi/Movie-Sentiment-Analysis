import streamlit as st
import pickle
import re

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Preprocessing function (same as training)
def preprocess(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# UI
st.title("🎬 Movie Review Sentiment Analysis")

review = st.text_area("Enter your movie review:")

if st.button("Predict"):
    if review.strip() == "":
        st.warning("Please enter a review!")
    else:
        clean_text = preprocess(review)
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)

        if prediction[0] == "positive":
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😡")