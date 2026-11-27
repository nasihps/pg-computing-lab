import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1. Load dataset
df = pd.read_csv('./spam.csv', encoding='latin-1')
if 'v1' in df.columns and 'v2' in df.columns:
    df = df[['v1', 'v2']]
elif 'Category' in df.columns and 'Message' in df.columns:
    df = df[['Category', 'Message']]
df.columns = ['label', 'message']
print('Dataset Sample:\n', df.head())

# 2. Separate input (X) and output (y)
X = df['message']
y = df['label']

# 3. Split dataset (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Transform features (fit on train, transform both)
transformer = CountVectorizer(stop_words='english')
X_train = transformer.fit_transform(X_train)
X_test = transformer.transform(X_test)

# 5. Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# 6. Predict on test data
y_pred = model.predict(X_test)

# 7. Display performance
print('\nMODEL PERFORMANCE')
print('Accuracy:', round(accuracy_score(y_test, y_pred) * 100, 2), '%')

# 8. Extra: Test custom message
user_msg = input('\nEnter a message to test: ')
user_vec = transformer.transform([user_msg])
prediction = model.predict(user_vec)[0]
print('Prediction:', prediction.upper())
