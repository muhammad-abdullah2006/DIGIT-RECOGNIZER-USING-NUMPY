import numpy as np

# 1. LOAD MNIST DATA

data = np.load("mnist.npz")

X_train = data["x_train"]
y_train = data["y_train"]
X_test = data["x_test"]
y_test = data["y_test"]

# Convert 28 x 28 into 784 numbers

X_train = X_train.reshape(X_train.shape[0], 784)
X_test = X_test.reshape(X_test.shape[0], 784)

# Convert pixels from 0-255 to 0-1

X_train = X_train / 255.0
X_test = X_test / 255.0

# 4. ONE-HOT ENCODING

def one_hot(labels):
    result = np.zeros((len(labels), 10))
    for i in range(len(labels)):
        number = labels[i]
        result[i][number] = 1
    return result

Y_train = one_hot(y_train)

# 5. CREATE WEIGHTS AND BIASES

np.random.seed(42)

# input layer to hidden layer 784 x 64
# He initialization - better suited for ReLU than plain *0.01 scaling
W1 = np.random.randn(784, 64) * np.sqrt(2.0 / 784)
b1 = np.zeros((1, 64))

# hidden layer to output layer 64 x 10
W2 = np.random.randn(64, 10) * np.sqrt(2.0 / 64)
b2 = np.zeros((1, 10))

# 6. RELU ACTIVATION FUNCTION

def relu(x):
    return np.maximum(0, x)

# 7. RELU DERIVATIVE

def relu_derivative(x):
    result = np.zeros(x.shape)
    result[x > 0] = 1
    return result

# 8. SOFTMAX FUNCTION (numerically stable)

def softmax(x):
    x_shifted = x - np.max(x, axis=1, keepdims=True)  # prevents overflow
    exp_values = np.exp(x_shifted)
    probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
    return probabilities

# 9. TRAINING SETTINGS

learning_rate = 0.1
epochs = 10          # number of times to iterate through the entire dataset
batch_size = 32       # number of samples to process before updating the weights

# 10. TRAIN THE NETWORK
# NOTE: X_train has 60,000 samples - the full training loop below already
# iterates through ALL of them every epoch, in batches of 32.

for epoch in range(epochs):

    # Shuffle data
    random_indices = np.random.permutation(len(X_train))
    X_train = X_train[random_indices]
    Y_train = Y_train[random_indices]
    y_train = y_train[random_indices]   # keep original labels in sync too

    # BATCH LOOP
    for start in range(0, len(X_train), batch_size):
        end = start + batch_size
        X = X_train[start:end]
        Y = Y_train[start:end]

        # FORWARD PROPAGATION
        Z1 = np.dot(X, W1) + b1
        A1 = relu(Z1)

        # --Output layer--
        Z2 = np.dot(A1, W2) + b2
        A2 = softmax(Z2)

        # BACKPROPAGATION
        number_of_samples = len(X)
        error_output = A2 - Y

        # Calculate gradients for W2 and b2
        dW2 = np.dot(A1.T, error_output)
        dW2 = dW2 / number_of_samples

        db2 = np.sum(error_output, axis=0, keepdims=True)
        db2 = db2 / number_of_samples

        # Hidden layer error
        error_hidden = np.dot(error_output, W2.T) * relu_derivative(Z1)

        # Calculate gradients for W1 and b1
        dW1 = np.dot(X.T, error_hidden)
        dW1 = dW1 / number_of_samples

        db1 = np.sum(error_hidden, axis=0, keepdims=True)
        db1 = db1 / number_of_samples

        # UPDATE WEIGHTS
        W2 = W2 - learning_rate * dW2
        b2 = b2 - learning_rate * db2

        W1 = W1 - learning_rate * dW1
        b1 = b1 - learning_rate * db1

    # ---- Print loss at the end of each epoch (on full training set) ----
    Z1_full = relu(np.dot(X_train, W1) + b1)
    A2_full = softmax(np.dot(Z1_full, W2) + b2)
    loss = -np.mean(np.sum(Y_train * np.log(A2_full + 1e-8), axis=1))
    print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss:.4f}")

# 11. CHECK ACCURACY ON TRAINING SET (60,000 samples)

Z1_train = relu(np.dot(X_train, W1) + b1)
A2_train = softmax(np.dot(Z1_train, W2) + b2)
train_predictions = np.argmax(A2_train, axis=1)

train_correct = np.sum(train_predictions == y_train)
train_total = len(X_train)
train_accuracy = train_correct / train_total

print("\n--- TRAIN SET RESULTS ---")
print("Correct:", train_correct)
print("Total:", train_total)          # will print 60000
print("Accuracy:", train_accuracy * 100, "%")

# 12. TEST THE MODEL ON TEST SET (10,000 samples, vectorized)

Z1 = relu(np.dot(X_test, W1) + b1)
A2 = softmax(np.dot(Z1, W2) + b2)
predictions = np.argmax(A2, axis=1)

correct = np.sum(predictions == y_test)
total = len(X_test)
accuracy = correct / total

print("\n--- TEST SET RESULTS ---")
print("Correct:", correct)
print("Total:", total)                # will print 10000
print("Accuracy:", accuracy * 100, "%")

# TEST FOR A SINGLE IMAGE

index = 0
image = X_test[index:index + 1]

Z1 = np.dot(image, W1) + b1
A1 = relu(Z1)
Z2 = np.dot(A1, W2) + b2
A2 = softmax(Z2)

prediction = np.argmax(A2)

print("\nActual:", y_test[index])
print("Predicted:", prediction)

# SAVE THE WEIGHTS AND BIASES

np.savez("weights_biases.npz", W1=W1, b1=b1, W2=W2, b2=b2)

# THE END