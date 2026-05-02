from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.datasets import mnist  # using mnist (filter to binary: 0 vs 1)
import matplotlib.pyplot as plt
import numpy as np

(X_train, y_train), (X_test, y_test) = mnist.load_data()

train_mask = (y_train == 0) | (y_train == 1)
test_mask  = (y_test  == 0) | (y_test  == 1)
X_train, y_train = X_train[train_mask], y_train[train_mask]
X_test,  y_test  = X_test[test_mask],  y_test[test_mask]

X_train, X_test = X_train/255.0, X_test/255.0  # normalize
X_train = X_train.reshape(-1,28,28,1)
X_test  = X_test.reshape(-1,28,28,1)

# --- Model ---
model = Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)),  # add/change filters/activation
    MaxPooling2D((2,2)),  # max/avg pooling
    Dropout(0.25),  # adjust rate
    Conv2D(64,(3,3),activation='relu'),
    MaxPooling2D((2,2)),
    Dropout(0.25),
    Flatten(),
    Dense(64,activation='relu'),
    Dropout(0.5),
    Dense(1,activation='sigmoid')  # binary output
])

# --- Compile ---
model.compile(
    optimizer='adam',  # adam, sgd, rmsprop, adamax
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- Train ---
history = model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

# --- Test (evaluate) ---
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# --- Predict + Show Images ---
pred = model.predict(X_test[:5])
pred_labels = (pred > 0.5).astype(int).flatten()

plt.figure(figsize=(10,3))
for i in range(5):
    plt.subplot(1,5,i+1)
    plt.imshow(X_test[i].reshape(28,28), cmap='gray')
    plt.title(f"P:{pred_labels[i]}\nT:{y_test[i]}")
    plt.axis('off')
plt.show()

# --- Plot Loss ---
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.show()