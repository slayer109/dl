import numpy as np
w = np.zeros(2)
b = 0
lr = 0.1

# AND gate
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,0,0,1]) #for or [0, 1, 1, 1]

for epoch in range(10):
    for x, label in zip(X, y):
        pred = 1 if np.dot(x, w) + b >= 0 else 0
        error = label - pred
        w += lr * error * x
        b += lr * error

print("Testing:")
for x in X:
    pred = 1 if np.dot(x, w) + b >= 0 else 0
    print(x, "->", pred)
