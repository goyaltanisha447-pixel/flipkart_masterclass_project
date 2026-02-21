import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import io
from google.colab import files
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


import pandas as pd
from google.colab import drive
import os

# 1. MOUNT GOOGLE DRIVE
# This will ask for permission the first time you run it in a session.
drive.mount('/content/drive')

# 2. DEFINE YOUR PERMANENT PATH
# Change this path if you put the file in a subfolder (e.g., '/content/drive/MyDrive/Project/Tweets.csv')
file_path = '/content/drive/MyDrive/Tweets.csv'

# 3. LOAD THE DATA
if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    # Basic Cleaning: Remove rows with missing text
    df = df.dropna(subset=['text'])
    print(f"✅ Success! Loaded {len(df)} rows from Google Drive.")
else:
    print(f"❌ Error: File not found at {file_path}")
    print("Double-check that the file name in your Google Drive matches exactly.")

df.head()


3.# TEXT PREPROCESSING
# ---------------------------------------------------------
def clean_tweet(text):
    text = str(text)
    text = re.sub(r'http\S+', '', text)            # Remove URLs
    text = re.sub(r'@[A-Za-z0-9]+', '', text)      # Remove Mentions
    text = re.sub(r'[^a-zA-Z\s]', '', text)        # Remove Special Characters/Numbers
    return text.lower().strip()

df['clean_text'] = df['text'].apply(clean_tweet)


# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------
# Sentiment Distribution Plot
plt.figure(figsize=(8, 5))
sns.countplot(x='sentiment', data=df, palette='magma')
plt.title('Distribution of Sentiments')
plt.show()

# Text Length Analysis
df['text_length'] = df['clean_text'].apply(len)
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='text_length', hue='sentiment', kde=True)
plt.title('Tweet Length Distribution by Sentiment')
plt.show()
# WordCloud for Positive Tweets
pos_text = " ".join(df[df['sentiment']=='positive']['clean_text'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(pos_text)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Common Words in Positive Tweets')
plt.show()


# 5. EMBEDDING GENERATION (Sentence Transformers)
# ---------------------------------------------------------
# We use 'all-MiniLM-L6-v2' as a robust alternative to OpenAI/Gemini
print("\nGenerating Embeddings... (this might take 1-2 minutes)")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = embed_model.encode(df['clean_text'].tolist(), show_progress_bar=True)

# Map labels to numbers
label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
y = df['sentiment'].map(label_map)
X = embeddings

# 6. MODEL TRAINING & EVALUATION
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# XGBoost Classifier
xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
xgb_model.fit(X_train, y_train)

# Evaluation
y_pred = xgb_model.predict(X_test)
target_names = ['negative', 'neutral', 'positive']

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred, target_names=target_names))
# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix: XGBoost with Embeddings')
plt.show()

# 7. CUSTOM PREDICTIONS (5 EXAMPLES)
# ---------------------------------------------------------
def get_custom_predictions(tweet_list):
    print("\n--- CUSTOM PREDICTIONS ---")
    cleaned_examples = [clean_tweet(t) for t in tweet_list]
    example_embeds = embed_model.encode(cleaned_examples)
    preds = xgb_model.predict(example_embeds)

    inv_map = {v: k for k, v in label_map.items()}
    for tweet, p in zip(tweet_list, preds):
        print(f"Tweet: {tweet}")
        print(f"Predicted Sentiment: {inv_map[p].upper()}\n")
    my_tweets = [
    "I'm so happy with how this project turned out!",
    "This service is absolutely terrible, never using it again.",
    "The weather today is okay, nothing special.",
    "I love the new design but it's a bit slow.",
    "Worst experience ever. Waste of time."
]

get_custom_predictions(my_tweets)
