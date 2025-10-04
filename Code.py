#  Import libraries
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#  Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("movie_review.csv")
print(df.head())

# Drop rows with missing reviews
df = df.dropna(subset=['review'])

# Removing HTML tags

def remove_html_tags(text):
    pattern = re.compile(r"<.*?>")
    return pattern.sub(" ", text)

df['review'] = df['review'].apply(remove_html_tags)

# Initialize stemmer & stopwords
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

#  Preprocess text
corpus = []
for review in df['review']:
    review = re.sub('[^a-zA-Z]', ' ', review) 
    review = review.lower()
    tokens = word_tokenize(review)  
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    cleaned_review = ' '.join(tokens)
    corpus.append(cleaned_review)               
# TF-IDF
Tf=TfidfVectorizer(ngram_range=(1, 2))  
X = tf.fit_transform(corpus)

# Encode target
y = pd.get_dummies(df['label']).values[:, 1]  

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

#  Train model
classifier = RandomForestClassifier()
classifier.fit(X_train, y_train)

# Make Predictions
y_pred = classifier.predict(X_test)

#  Evaluation
print( accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
