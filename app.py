import streamlit as st
import pickle
import pandas as pd
import re
import string

# Page Configuration
st.set_page_config(
    page_title="Fake News Detection",
    layout="wide"
)

# Load Models
LR = pickle.load(open("models/logistic_regression.pkl","rb"))
DT = pickle.load(open("models/decision_tree.pkl","rb"))
GBC = pickle.load(open("models/gradient_boosting.pkl","rb"))
RFC = pickle.load(open("models/random_forest.pkl","rb"))
vectorizer = pickle.load(open("models/tfidf_vectorizer.pkl","rb"))


# Text Cleaning
def wordopt(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W"," ", text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    return text


# Prediction Label
def output_label(n):
    if n == 0:
        return "Fake News"
    else:
        return "Real News"


# Sidebar
st.sidebar.title("Fake News Detection")

st.sidebar.markdown("""
### Models Used

- Logistic Regression
- Decision Tree
- Gradient Boosting
- Random Forest

### NLP

- Text Cleaning
- TF-IDF Vectorization

---

Developed using Streamlit
""")


# Main Title
st.title("Fake News Detection System")

st.write(
    "Paste any news article below and predict whether it is **Real** or **Fake** using Machine Learning."
)


# Text Input
news = st.text_area(
    "Paste News Article",
    height=250
)


# Model Selection
model = st.selectbox(
    "Choose Model",
    [
        "Logistic Regression",
        "Decision Tree",
        "Gradient Boosting",
        "Random Forest"
    ]
)


# Prediction
if st.button("Predict"):

    if news.strip()=="":

        st.warning("Please enter news text.")

    else:

        clean = wordopt(news)

        vect = vectorizer.transform([clean])

        if model=="Logistic Regression":

            prediction = LR.predict(vect)[0]
            probability = LR.predict_proba(vect)[0]

        elif model=="Decision Tree":

            prediction = DT.predict(vect)[0]

            probability = [0,0]
            probability[prediction]=1

        elif model=="Gradient Boosting":

            prediction = GBC.predict(vect)[0]
            probability = GBC.predict_proba(vect)[0]

        else:

            prediction = RFC.predict(vect)[0]
            probability = RFC.predict_proba(vect)[0]

        st.subheader("Prediction")

        if prediction==1:

            st.success(output_label(prediction))

        else:

            st.error(output_label(prediction))

        st.subheader("Confidence")

        if len(probability)==2:

            fake_prob = probability[0]
            real_prob = probability[1]

            col1,col2 = st.columns(2)

            with col1:

                st.metric("Fake",f"{fake_prob*100:.2f}%")

                st.progress(float(fake_prob))

            with col2:

                st.metric("Real",f"{real_prob*100:.2f}%")

                st.progress(float(real_prob))

        st.subheader("Cleaned Text")

        st.write(clean)


# Compare All Models
st.markdown("---")

if st.button("Compare All Models"):

    if news.strip()=="":

        st.warning("Enter article first.")

    else:

        clean = wordopt(news)

        vect = vectorizer.transform([clean])

        result = pd.DataFrame({

            "Model":[

                "Logistic Regression",
                "Decision Tree",
                "Gradient Boosting",
                "Random Forest"

            ],

            "Prediction":[

                output_label(LR.predict(vect)[0]),
                output_label(DT.predict(vect)[0]),
                output_label(GBC.predict(vect)[0]),
                output_label(RFC.predict(vect)[0])

            ]

        })

        st.dataframe(result,use_container_width=True)

# Footer
st.markdown("---")

st.caption("Built using Streamlit | Fake News Detection using Machine Learning")