import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report

# Load dataset
data = pd.read_csv("data/diabetes.csv")

X = data.drop("Outcome",axis=1)
y = data["Outcome"]

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model=RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_split=5,
    random_state=42
)


# Train
model.fit(X_train,y_train)

# Predict
predictions=model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,predictions))

print("\nClassification Report")
print(classification_report(y_test,predictions))