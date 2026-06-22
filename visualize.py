import pandas as pd
import matplotlib.pyplot as plt

# Load data
data = pd.read_csv("data/diabetes.csv")

# Plot diabetes counts
data["Outcome"].value_counts().plot(kind="bar")

plt.xticks([0,1],["No Diabetes","Diabetes"])
plt.xlabel("Condition")
plt.ylabel("Count")
plt.title("Diabetes Distribution")

plt.show()