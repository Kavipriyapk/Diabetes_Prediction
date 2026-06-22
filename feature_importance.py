import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("data/diabetes.csv")

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Get importance values
importance = model.feature_importances_

# Create dataframe
features = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

# Sort values
features = features.sort_values(
    by="Importance",
    ascending=False
)

print(features)

# Plot
plt.figure(figsize=(10,5))

plt.bar(
    features["Feature"],
    features["Importance"]
)

plt.xticks(rotation=45)

plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.show()