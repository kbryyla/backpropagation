"""
[StudyHours, Absence, PrevGrade]
           ↓
       Hidden Layer (ReLU)
           ↓
      Output (Sigmoid)

"""

import numpy as np

np.random.seed(42)

N = 200

study_hours = np.random.uniform(0, 10, N)
absence = np.random.uniform(0, 5, N)
prev_grade = np.random.uniform(30, 90, N)

# Gerçekçi kural (öğrenciler böyle davranıyor)
y = (
    0.4 * study_hours
    - 0.6 * absence
    + 0.03 * prev_grade
    + np.random.normal(0, 0.5, N)
) > 3

y = y.astype(int)

X = np.column_stack([study_hours, absence, prev_grade])
indices = np.arange(len(X))
np.random.shuffle(indices)

split = int(0.8 * len(X))
train_idx = indices[:split]
test_idx  = indices[split:]

X_train, y_train = X[train_idx], y[train_idx]
X_test,  y_test  = X[test_idx],  y[test_idx]

mean = X_train.mean(axis=0)
std  = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test  = (X_test  - mean) / std


# Scale SADECE train ile
mean = X_train.mean(axis=0)
std  = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test  = (X_test  - mean) / std
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def sigmoid(x):
    x = np.clip(x, -20, 20)
    return 1 / (1 + np.exp(-x))


W1 = np.random.randn(3, 16) * np.sqrt(2 / 3)
b1 = np.zeros((1, 16))

W2 = np.random.randn(16, 1) * np.sqrt(2 / 16)
b2 = np.zeros((1, 1))

lr = 0.005


def forward(X):
    z1 = X @ W1 + b1
    h = relu(z1)

    z2 = h @ W2 + b2
    y_hat = sigmoid(z2)

    return z1, h, y_hat

def backward(X, y, z1, h, y_hat):
    global W1, b1, W2, b2

    N = len(X)

    # Binary Cross Entropy gradient
    dL_dz2 = y_hat - y.reshape(-1, 1)

    dW2 = h.T @ dL_dz2 / N
    db2 = np.mean(dL_dz2, axis=0)

    dh = dL_dz2 @ W2.T
    dz1 = dh * relu_derivative(z1)

    dW1 = X.T @ dz1 / N
    db1 = np.mean(dz1, axis=0)

    # Gradient clipping
    max_norm = 1.0
    for grad in [dW1, dW2]:
        norm = np.linalg.norm(grad)
        if norm > max_norm:
            grad *= max_norm / norm

    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1

for epoch in range(200):
    z1, h, y_hat = forward(X_train)
    backward(X_train, y_train, z1, h, y_hat)

    if epoch % 200 == 0:
        loss = -np.mean(
            y_train * np.log(y_hat + 1e-8)
            + (1 - y_train) * np.log(1 - y_hat + 1e-8)
        )
        print(f"Epoch {epoch} | Train Loss: {loss:.4f}")

_, _, y_hat_test = forward(X_test)

# 0–1 karar
y_pred = (y_hat_test > 0.5).astype(int).flatten()

accuracy = (y_pred == y_test).mean()
print("Test Accuracy:", accuracy)

TP = np.sum((y_pred == 1) & (y_test == 1))
TN = np.sum((y_pred == 0) & (y_test == 0))
FP = np.sum((y_pred == 1) & (y_test == 0))
FN = np.sum((y_pred == 0) & (y_test == 1))

print("TP:", TP, "FP:", FP)
print("FN:", FN, "TN:", TN)

print("y_hat_test min:", y_hat_test.min())
print("y_hat_test max:", y_hat_test.max())
print("y_hat_test mean:", y_hat_test.mean())
