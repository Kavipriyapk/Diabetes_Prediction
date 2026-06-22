import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("data/diabetes.csv")

X = data.drop("Outcome",axis=1)
y = data["Outcome"]

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

for k in range(1,21):

    model=KNeighborsClassifier(n_neighbors=k)

    model.fit(X_train,y_train)

    predictions=model.predict(X_test)

    accuracy=accuracy_score(y_test,predictions)

    print("K =",k," Accuracy =",accuracy)

model.fit(X_train,y_train)

predictions=model.predict(X_test)

print("KNN Accuracy:",accuracy_score(y_test,predictions))