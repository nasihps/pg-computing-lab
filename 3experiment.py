import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)

# 1. Load dataset
df = pd.read_csv('./heart.csv')
print('Dataset Sample:\n', df.head())

# 2. Separate input and output
X = df.drop('target', axis=1)
y = df['target']

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scale data and train Logistic Regression
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Predict heart disease
y_pred = model.predict(X_test)

# 6. Display performance
print('\nMODEL PERFORMANCE')
print('Accuracy:', round(accuracy_score(y_test, y_pred)*100, 2), '%')
print('Precision:', round(precision_score(y_test, y_pred), 2))
print('Recall:', round(recall_score(y_test, y_pred), 2))
print('F1 Score:', round(f1_score(y_test, y_pred), 2))

# 7. Generate graphs
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].hist(df['age'], bins=10, edgecolor='black')
ax[0].set_title('Age Distribution')
ax[0].set_xlabel('Age')
df['target'].value_counts().sort_index().plot(kind='bar', ax=ax[1], edgecolor='black')
ax[1].set_title('Heart Disease Distribution')
ax[1].set_xlabel('0: No Disease, 1: Disease')
ax[1].set_ylabel('Patients')
cm = confusion_matrix(y_test, y_pred)
ax[2].imshow(cm, cmap='Blues')
ax[2].set_title('Confusion Matrix')
ax[2].set_xlabel('Predicted')
ax[2].set_ylabel('Actual')
ax[2].set_xticks([0, 1])
ax[2].set_yticks([0, 1])

for i in range(2):
    for j in range(2):
        ax[2].text(j, i, cm[i, j], ha='center', va='center')
plt.tight_layout()
plt.show()