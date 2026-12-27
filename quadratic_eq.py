import numpy as np

# Training data
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 21, 25, 30, 34, 35, 40, 45], dtype=float)
Y = X**2

# Initialize parameters
a = 0.0
b = 0.0
c = 0.0

learning_rate = 0.000001
epochs = 90000

# Training loop
for epoch in range(epochs):

    # Forward propagation
    prediction = a * X**2 + b * X + c  # y = ax^2 + bx + c => 1*x^2 + 0*x + 0

    # Calculate error and loss
    error = prediction - Y
    loss = np.mean(error ** 2)

    # Backpropagation
    da = (2 / len(X)) * np.sum(error * X**2)
    db = (2 / len(X)) * np.sum(error * X)
    dc = (2 / len(X)) * np.sum(error)

    # Gradient descent
    a -= learning_rate * da
    b -= learning_rate * db
    c -= learning_rate * dc

# Results
print("A", a)
print("B", b)
print("C", c)
print("Final loss: ", loss)

x_test = 69
y_test = a* x_test**2 + b * x_test + c

print("Prediction for square = ", y_test)

# Test
# test_input = 6
# result = weight * test_input + bias
#
# print("Prediction for x=6:", result)
