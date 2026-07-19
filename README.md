# Real-Time Fake News Detection

A Machine Learning and NLP-based web application that classifies news articles as **Real** or **Fake** using TF-IDF Vectorization and multiple supervised machine learning algorithms. The project includes an interactive Streamlit interface for real-time text classification.

---

## Project Overview

This project aims to detect fake news using Natural Language Processing (NLP) and Machine Learning. It preprocesses news articles, converts them into numerical features using TF-IDF Vectorization, and predicts whether the news is real or fake using multiple machine learning models.

---

## Features

- Text preprocessing and cleaning
- TF-IDF Vectorization
- Multiple machine learning models
- Interactive Streamlit web application
- Instant news prediction
- Model comparison

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit
- Pickle

---

## Machine Learning Models

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

---

## Project Structure

```text
Real-Time-Fake-News-Detection/
│
├── app.py
├── Fake_News_Detection.ipynb
├── requirements.txt
├── manual_testing.csv
├── README.md
│
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   └── tfidf_vectorizer.pkl
│
└── screenshots/
    └── app_ui.jpg
```

---

## Installation

### Clone the repository

```bash
git clone https://github.com/rihanyawar/Fake-News-Detection.git
```

### Navigate to the project directory

```bash
cd Real-Time-Fake-News-Detection
```

### Install the required packages

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app.py
```

---

## Application Preview

![Application UI](screenshots/app_ui.jpg)

---

## Workflow

```text
News Article
      │
      ▼
Text Preprocessing
      │
      ▼
TF-IDF Vectorization
      │
      ▼
Machine Learning Model
      │
      ▼
Prediction
      │
      ▼
Real News / Fake News
```

---

## Future Enhancements

- Live News API integration
- Real-time news analysis
- Prediction confidence scores
- Full article analysis
- Explainable AI using SHAP/LIME
- Streamlit Cloud deployment
- Improved user interface

---

## Author

**Mohd Rihan Yawar**

GitHub: https://github.com/rihanyawar