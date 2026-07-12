# 😊 AI-Powered Sentiment Analysis using Sentence Transformers & XGBoost

An AI-powered sentiment analysis system that classifies tweets into **Positive**, **Neutral**, and **Negative** sentiments using **Sentence Transformer embeddings** and an **XGBoost Classifier**. The project also includes data preprocessing, exploratory data analysis (EDA), visualization, and custom sentiment prediction.

---

## 🚀 Features

* Tweet text preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Sentiment distribution visualization
* Tweet length analysis
* Word Cloud generation for positive tweets
* Sentence embeddings using **all-MiniLM-L6-v2**
* Sentiment classification with **XGBoost**
* Model evaluation using Accuracy, Classification Report, and Confusion Matrix
* Predict sentiment for custom user-input tweets

---

## 🛠️ Tech Stack

* **Python**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Seaborn**
* **WordCloud**
* **Sentence Transformers**
* **XGBoost**
* **Scikit-learn**
* **Google Colab**

---

## 📂 Dataset

The project uses a **Tweets.csv** dataset containing:

* Tweet Text (`text`)
* Sentiment Label (`positive`, `neutral`, `negative`)

---

## ⚙️ Project Workflow

1. Load the dataset from Google Drive.
2. Clean tweet text by removing:

   * URLs
   * User mentions
   * Special characters
   * Numbers
3. Perform Exploratory Data Analysis:

   * Sentiment Distribution
   * Tweet Length Analysis
   * Word Cloud Visualization
4. Generate semantic embeddings using **SentenceTransformer (all-MiniLM-L6-v2)**.
5. Convert sentiment labels into numerical classes.
6. Train an **XGBoost Classifier** on the generated embeddings.
7. Evaluate model performance using:

   * Accuracy
   * Classification Report
   * Confusion Matrix
8. Predict sentiments for custom tweets entered by the user.

---

## 📊 Model Performance

The model is evaluated using:

* Accuracy Score
* Precision
* Recall
* F1-Score
* Confusion Matrix

These metrics help measure the effectiveness of the sentiment classification model.

---

## 🔍 Sample Predictions

Example inputs:

* *"I'm so happy with how this project turned out!"*
* *"This service is absolutely terrible."*
* *"The weather today is okay, nothing special."*
* *"I love the new design but it's a bit slow."*
* *"Worst experience ever. Waste of time."*

Output:

* Positive
* Negative
* Neutral

---

## 📁 Project Structure

```text
├── Tweets.csv
├── sentiment_analysis.py
├── requirements.txt
└── README.md
```

---

## ▶️ Installation

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

```bash
python sentiment_analysis.py
```

---

## 🎯 Future Enhancements

* Fine-tune transformer models such as **BERT**, **RoBERTa**, or **DistilBERT**.
* Deploy the model using **Gradio**, **Streamlit**, or **Flask**.
* Support multilingual sentiment analysis.
* Enable real-time sentiment prediction from Twitter/X data.
* Integrate explainable AI (XAI) techniques for prediction interpretation.

---

## 👩‍💻 Author

**Tanisha Goyal**

B.Tech (AI & ML) Student | Full Stack Developer | AI Enthusiast

---

⭐ If you found this project useful, consider starring the repository and sharing your feedback!

