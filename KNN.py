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

def knn(x_test, k):

    distances = []

    
    for x, y in zip(X_train, Y_train):
        distance = np.sqrt(np.sum((x_test - x)**2))
        distances.append((distance, y))

    
    distances.sort(key=lambda x: x[0])

    
    nearest_neighbors = distances[:k]

    
    class_votes = {}

    for distance, neighbor_class in nearest_neighbors:
        if neighbor_class in class_votes:
            class_votes[neighbor_class] += 1
        else:
            class_votes[neighbor_class] = 1

    return max(class_votes, key=class_votes.get)


Y_pred = [knn(x, 3) for x in X_test]

print("Actual values:", Y_test)
print("Predicted values:", np.array(Y_pred))
print("Accuracy:", accuracy_score(Y_test, Y_pred))
print("Confusion Matrix:\n", confusion_matrix(Y_test, Y_pred))