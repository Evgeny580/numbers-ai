import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)
X = np.array([[0], [1], [2], [3], [4], [5]])
Y = np.array([[0], [0.5], [1], [1.5], [2], [2.5]])
np.random.seed(42)
input_neurons = 1
hidden_neurons = 2
output_neurons = 1

weights_input_hidden = np.random.rand(input_neurons, hidden_neurons)
weights_hidden_output = np.random.rand(hidden_neurons, output_neurons)

bias_hidden = np.random.rand(hidden_neurons)
bias_output = np.random.rand(output_neurons)

lr = 0.001

epochs = 10000
for epoch in range(epochs):
    hidden_layer_input = np.dot(X, weights_input_hidden) + bias_hidden
    hidden_layer_output = sigmoid(hidden_layer_input)
    final_input = np.dot(hidden_layer_output, weights_hidden_output) + bias_output
    final_output = sigmoid(final_input)
    error = Y - final_output

    d_output = error * sigmoid_derivative(final_output)

    error_hidden = d_output.dot(weights_hidden_output.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_layer_output)

    weights_hidden_output += hidden_layer_output.T.dot(d_output) * lr
    bias_output += np.sum(d_output, axis=0) * lr
    weights_input_hidden += X.T.dot(d_hidden) * lr
    bias_hidden += np.sum(d_hidden, axis=0) * lr

    if epoch % 1000 == 0:
        print(f'Epoch {epoch}, Error: {np.mean(np.abs(error)):.5f}')

test_input = np.array([[0]])
hidden_layer_input = np.dot(test_input, weights_input_hidden) + bias_hidden
hidden_layer_output = sigmoid(hidden_layer_input)

final_input = np.dot(hidden_layer_output, weights_hidden_output) + bias_output
final_output = sigmoid(final_input)

print(f'Prediction for input 6: {final_output[0][0]:.5f}')