import math


def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_derivative(sigmoid_output):
    # σ'(z) = σ(z)(1 - σ(z))
    return sigmoid_output * (1 - sigmoid_output)

# Input & target
x = 1.0
y = 1.0

# Weights & biases
w1 = 0.5
b1 = 0.0
w2 = 0.5
b2 = 0.0

lr = 0.1

#hidden layer
z1 = w1 * x + b1
h = sigmoid(z1)

#output layer

z2 = w2 * h + b2
y_hat = sigmoid(z2)

#loss(mse)

loss = (y - y_hat)**2
print("loss:",loss)

#backward pass

dL_dyhat = -2 * (y - y_hat)

#output layer

dyhat_dz2 = sigmoid_derivative(y_hat)
dL_dz2 = dL_dyhat * dyhat_dz2

dL_dw2 = dL_dz2 * h
dL_db2 = dL_dz2 * 1

#hidden layer

dL_dh = dL_dz2 * w2
dh_dz1 = sigmoid_derivative(h)
dL_dz1 = dL_dh * dh_dz1

dL_dw1 = dL_dz1 * x
dL_db1 = dL_dz1 * 1

#weights updates

w2 -= lr * dL_dw2
b2 -= lr * dL_db2

w1 -= lr * dL_dw1
b1 -= lr * dL_db1


print("Updated weights:")
print("w1:", w1, "b1:", b1)
print("w2:", w2, "b2:", b2)


for epoch in range(10):

    #forward
    z1 = w1 * x + b1
    h = sigmoid(z1)

    z2 = w2 * h + b2
    y_hat = sigmoid(z2)

    loss = (y - y_hat) ** 2

    dL_dyhat = -2 * (y - y_hat)

    dL_dz2 = dL_dyhat * sigmoid_derivative(y_hat)
    dL_dw2 =  dL_dz2 * h

    dL_dz1 = (dL_dz2 * w2) * sigmoid_derivative(h)
    dL_dw1 = dL_dz1 * x

    w2 -= lr * dL_dw2
    w1 -= lr * dL_dw1
    print(f"Epoch {epoch + 1} | Loss: {loss:.4f}")
