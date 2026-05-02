from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.datasets import fashion_mnist  
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# --- Data ---
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
X_train, X_test = X_train/255.0, X_test/255.0  # normalize, can reshape/augment
X_train = X_train.reshape(-1,28,28,1)
X_test = X_test.reshape(-1,28,28,1)
y_train, y_test = to_categorical(y_train), to_categorical(y_test)  # multiclass

# --- Model ---
model = Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)),  # add layers/change filters/activation
    MaxPooling2D((2,2)),  # max/avg pooling
    Conv2D(64,(3,3),activation='relu'), 
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64,activation='relu'),  
    Dense(10,activation='softmax')  # 10 classes
])

# --- Compile ---
model.compile(
    optimizer='adam',  # adam, sgd, rmsprop, adamax
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- Train ---
history = model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

# --- Test ---
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# --- Plot Loss ---
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.show()