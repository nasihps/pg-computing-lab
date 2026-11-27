import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Step 3: Load the Dataset
# Reading the SMS spam dataset from spam.csv
df = pd.read_csv(r'./spam.csv', encoding='latin-1')

# Select and rename relevant columns based on common spam.csv formats
if 'v1' in df.columns and 'v2' in df.columns:
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']

elif 'Category' in df.columns and 'Message' in df.columns:
    df = df[['Category', 'Message']]
    df.columns = ['label', 'message']

# Step 4: Display Dataset Information
print("--- Step 4: Dataset Preview ---")
print(df.head())

# Step 5: Separate Features and Labels
X = df['message'] # Features (SMS text messages)
y = df['label'] # Labels (ham / spam)

# Step 6: Split the Dataset (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.20, random_state=42
)

# Step 7: Convert Text Data into Numerical Features
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 8: Train the Naive Bayes Model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Step 9: Predict on Test Data
y_pred = model.predict(X_test_vec)

# Step 10: Evaluate Model Performance
accuracy = accuracy_score(y_test, y_pred)

print(f"\n--- Step 10: Model Evaluation ---")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\n--- Step 11: Test Your Own Message ---")
user_msg = input("Enter a message to test: ")
user_vec = vectorizer.transform([user_msg])
prediction = model.predict(user_vec)[0]

print(f"Result: The message is predicted as -> {prediction.upper()}")