import streamlit as st
import pickle

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# -------------------------------
# Load Model and Vectorizer
# -------------------------------
try:
    with open("model.pkl", "rb") as model_file:
        model = pickle.load(model_file)

    with open("vectorizer.pkl", "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    st.success("✅ Model Loaded Successfully")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# -------------------------------
# Title
# -------------------------------
st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review below and click **Predict Sentiment**."
)

# -------------------------------
# User Input
# -------------------------------
review = st.text_area(
    "Movie Review",
    height=180,
    placeholder="Example: This movie was absolutely fantastic. I loved every scene!"
)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a movie review.")
    else:

        review_vector = vectorizer.transform([review])

        prediction = model.predict(review_vector)[0]

        probability = model.predict_proba(review_vector)

        confidence = max(probability[0]) * 100

        st.markdown("---")

        if prediction.lower() == "positive":
            st.success("😊 Positive Review")

        else:
            st.error("😞 Negative Review")

        st.write(f"**Confidence:** {confidence:.2f}%")

        st.progress(int(confidence))

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.title("About")

st.sidebar.info(
    """
This application predicts whether a movie review is **Positive** or **Negative**.

**Machine Learning Model**
- Logistic Regression

**Vectorizer**
- TF-IDF

**Dataset**
- IMDb Movie Reviews Dataset (50,000 reviews)
"""
)

st.sidebar.markdown("---")
st.sidebar.write("Developed using Streamlit")
