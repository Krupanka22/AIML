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

classes = np.unique(Y_train)

mean = {}
var = {}
prior = {}


for c in classes:
    X_c = X_train[Y_train == c]

    mean[c] = np.mean(X_c, axis=0)
    var[c] = np.var(X_c, axis=0) + 1e-9
    prior[c] = len(X_c) / len(X_train)



def probability(x, mean, var):
    return (1 / np.sqrt(2 * np.pi * var)) * \
           np.exp(-(x - mean)**2 / (2 * var))



def predict(x):
    scores = {}

    for c in classes:
        score = np.log(prior[c])

        for i in range(len(x)):
            score += np.log(probability(
                x[i], mean[c][i], var[c][i]
            ))

        scores[c] = score

    return max(scores, key=scores.get)


Y_pred = [predict(x) for x in X_test]

print("Actual values:", Y_test)
print("Predicted values:", np.array(Y_pred))
print("Accuracy:", accuracy_score(Y_test, Y_pred))
print("Confusion Matrix:\n", confusion_matrix(Y_test, Y_pred))