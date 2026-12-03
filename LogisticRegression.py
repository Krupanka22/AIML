import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

iris = load_iris()
X = iris.data
Y = iris.target

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logistic_regression(X, Y):
    m, n = X.shape

    w = np.zeros(n)
    b = 0
    alpha = 0.1

    for i in range(1000):

        
        z = np.dot(X, w) + b
        a = sigmoid(z)


        cost = -np.mean(Y * np.log(a + 1e-9) +
                       (1-Y) * np.log(1-a + 1e-9))


        dw = np.dot(X.T, a-Y) / m
        db = np.sum(a-Y) / m


        w = w - alpha * dw
        b = b - alpha * db

    return w, b



scores = []

for c in np.unique(Y_train):

    y = (Y_train == c).astype(int)

    w, b = logistic_regression(X_train, y)

    scores.append(sigmoid(np.dot(X_test, w) + b))

Y_pred = np.argmax(scores, axis=0)

print("Actual values:", Y_test)
print("Predicted values:", Y_pred)
print("Accuracy:", accuracy_score(Y_test, Y_pred))
print("Confusion Matrix:\n", confusion_matrix(Y_test, Y_pred))