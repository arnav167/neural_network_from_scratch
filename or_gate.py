import numpy as np

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]], dtype=float)

Y = np.array([0, 1, 1, 1], dtype=float)

weights = np.zeros(2)
bias = 0.0

learn_rate = 0.1
epochs = 5000

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


for epoch in range(epochs):

    z = X @ weights + bias

    prediction = sigmoid(z)

    loss = -np.mean(
    Y * np.log(prediction) + (1 - Y) * np.log(1 - prediction))
    dz = prediction - Y
    dw = (X.T @ dz) / len(X)
    db = np.sum(dz) / len(X)

    weights = weights - learn_rate * dw
    bias = bias - learn_rate * db




print("weight: ", weights)
print("Bias: ", bias)
print("final loss: ", loss)


