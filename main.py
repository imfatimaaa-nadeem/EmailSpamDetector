import pandas as pd 
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

df = pd.read_csv("Emails.csv")

x = df[['text']].copy()
y = df['spam']

x['text'] = x['text'].astype(str)
x['text'] = x['text'].apply(word_tokenize)


x['text'] = x['text'].apply(
    lambda words: [word.lower() for word in words]
)

stop_words = set(stopwords.words('english'))
x['text'] = x['text'].apply(
    lambda words: [word for word in words if word not in stop_words]
)

x['text'] = x['text'].apply(
    lambda words: [w for w in words if w not in string.punctuation]
)

ps = PorterStemmer()
x['text'] = x['text'].apply(
    lambda words: [ps.stem(word) for word in words]
)

x['text'] = x['text'].apply(
    lambda words: [w for w in words if len(w) > 2]
)


x['text'] = x['text'].apply(
    lambda words: [w for w in words if not w.isdigit()]
)

x_connected = x['text'].apply(lambda words: " ".join(words))
x_connected

vectorizer = TfidfVectorizer(max_features = 5000)
X = vectorizer.fit_transform(x_connected)
vectorizer.get_feature_names_out()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(accuracy_score(y_test, y_pred))

