import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load data
data = pd.read_csv("data/diabetes.csv")

X = data.drop("Outcome",axis=1)
y = data["Outcome"]

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = DecisionTreeClassifier()

# Train
model.fit(X_train,y_train)

# Predict
predictions=model.predict(X_test)

# Accuracy
accuracy=accuracy_score(y_test,predictions)

print("Decision Tree Accuracy:",accuracy)