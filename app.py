import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()
    for i in text:
        y.append(ps.stem(i))
    return y

# Load vectorizer and model
tfidf = pickle.load(open("vectorizer.pkl","rb"))
model = pickle.load(open("model.pkl","rb"))

st.title("📧 Email Spam Classifier")

# Input box
input_sms = st.text_input("Enter your message")
if st.button("Predict"):
    
        # Transform
    transform_sms = transform_text(input_sms)
    transform_sms = " ".join(transform_sms)   # Convert list → string

        # Vectorize
    vector_input = tfidf.transform([transform_sms])

        # Predict
    result = model.predict(vector_input)[0]

        # Output
    if result == 1:
        st.header("🚨 Spam")
    else:
        st.header("✅ Not Spam")