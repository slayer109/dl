from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.datasets import mnist  # mnist digits 0–9
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np

# --- Data ---
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train, X_test = X_train/255.0, X_test/255.0  # normalize
X_train = X_train.reshape(-1,28,28,1)
X_test = X_test.reshape(-1,28,28,1)
y_train, y_test_cat = to_categorical(y_train), to_categorical(y_test)  # multiclass

# --- Model ---
model = Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)),  # add/change filters/activation
    MaxPooling2D((2,2)),  # max/avg pooling
    Dropout(0.25),  # adjust rate to reduce overfitting
    Conv2D(64,(3,3),activation='relu'),  # add more conv layers if needed
    MaxPooling2D((2,2)),
    Dropout(0.25),
    Flatten(),
    Dense(64,activation='relu'),  # change units/activation
    Dropout(0.5),
    Dense(10,activation='softmax')  # 10 classes
])

# --- Compile ---
model.compile(
    optimizer='adam',  # adam, sgd, rmsprop, adamax
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- Train ---
history = model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test_cat))

# --- Test (evaluate) ---
loss, acc = model.evaluate(X_test, y_test_cat)
print("Test Accuracy:", acc)

# --- Predict + Show Images ---
pred = model.predict(X_test[:5])
pred_labels = np.argmax(pred, axis=1)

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