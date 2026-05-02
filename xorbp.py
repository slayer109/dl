import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

np.random.seed(1)
input_layer_neurons = 2
hidden_layer_neurons = 4
output_neurons = 1

lr = 0.5
epochs = 20000

wh = np.random.uniform(-1, 1, size=(input_layer_neurons, hidden_layer_neurons))
bh = np.random.uniform(-1, 1, size=(1, hidden_layer_neurons))
wout = np.random.uniform(-1, 1, size=(hidden_layer_neurons, output_neurons))
bout = np.random.uniform(-1, 1, size=(1, output_neurons))

for i in range(epochs):
    # Forward
    hidden_layer_input = np.dot(X, wh) + bh
    hidden_layer_output = sigmoid(hidden_layer_input)

    output_layer_input = np.dot(hidden_layer_output, wout) + bout
    predicted_output = sigmoid(output_layer_input)

    # Backprop
    error = y - predicted_output
    d_predicted_output = error * sigmoid_derivative(predicted_output)

    error_hidden_layer = d_predicted_output.dot(wout.T)
    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output)

    # Update
    wout += hidden_layer_output.T.dot(d_predicted_output) * lr
    bout += np.sum(d_predicted_output, axis=0, keepdims=True) * lr
    wh += X.T.dot(d_hidden_layer) * lr
    bh += np.sum(d_hidden_layer, axis=0, keepdims=True) * lr

print("Testing XOR:")
for i in range(len(X)):
    print(f"{X[i]} -> {predicted_output[i][0]:.4f}")
print("Testing XOR (Binary Output):")
for i in range(len(X)):
    output = int(np.round(predicted_output[i][0]))
    print(f"{X[i]} -> {output}")