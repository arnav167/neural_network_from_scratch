
import numpy as np

# Training data
X = np.array([1, 2, 3, 4, 5], dtype=float)
Y = np.array([8, 11, 14, 17, 20], dtype=float)

# Initialize parameters
weight = 0.0
bias = 0.0

learning_rate = 0.01
epochs = 1000

# Training loop
for epoch in range(epochs):

    # Forward propagation
    prediction = weight * X + bias

    # Calculate error and loss
    error = prediction - Y
    loss = np.mean(error ** 2)

    # Backpropagation
    dw = (2 / len(X)) * np.sum(error * X)
    db = (2 / len(X)) * np.sum(error)

    # Gradient descent
    weight -= learning_rate * dw
    bias -= learning_rate * db

# Results
print("Weight:", weight)
print("Bias:", bias)
print("Final loss:", loss)

# Test
test_input = 6
result = weight * test_input + bias

print("Prediction for x=6:", result)
