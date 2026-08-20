import numpy as np

# 1. LOAD YOUR SAVED WEIGHTS

weights = np.load("weights_biases.npz")
W1 = weights["W1"]
b1 = weights["b1"]
W2 = weights["W2"]
b2 = weights["b2"]

test_data = np.load("mnist.npz")
X_test = test_data["x_test"][:10000]  # shape should be (10000, 28, 28) or (10000, 784)
y_test = test_data["y_test"][:10000]  # shape should be (10000,)

# 3. PREPROCESS (must match training exactly)

X_test = X_test.reshape(X_test.shape[0], 784)
X_test = X_test / 255.0

# 4. ACTIVATION FUNCTIONS (must match training)

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    x_shifted = x - np.max(x, axis=1, keepdims=True)
    exp_values = np.exp(x_shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)

# 5. FORWARD PROPAGATION (no training, just prediction)

Z1 = np.dot(X_test, W1) + b1
A1 = relu(Z1)

Z2 = np.dot(A1, W2) + b2
A2 = softmax(Z2)

# 6. GET PREDICTIONS AND ACCURACY

predictions = np.argmax(A2, axis=1)

correct = np.sum(predictions == y_test)
total = len(X_test)
accuracy = correct / total

print("Correct:", correct)
print("Total:", total)
print("Accuracy:", accuracy * 100, "%")