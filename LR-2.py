
import numpy as np

# Training data
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=float)
Y = np.array([12, 18, 25, 29, 38, 42, 49, 55, 61, 68, 72, 81], dtype=float)

# Initialize parameters
weight = 0.0
bias = 0.0

learning_rate = 0.01
epochs = 2000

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
    weight -=  learning_rate * dw
    bias -=learning_rate * db

# Results
print("Weight:", weight)
print("Bias:", bias)
print("Final loss:", loss)

# Test
test_input = 7.5
result = weight * test_input + bias

print("Prediction for x=7.5:", result)
