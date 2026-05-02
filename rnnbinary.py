import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE = 10000
MAX_LEN = 500

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
X_train = pad_sequences(X_train, maxlen=MAX_LEN)
X_test = pad_sequences(X_test, maxlen=MAX_LEN)

model = keras.Sequential([
    layers.Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN),
    layers.SimpleRNN(64),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',  # adam, sgd, rmsprop, adamax
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(X_train, y_train, epochs=3, validation_data=(X_test, y_test))

loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

pred = model.predict(X_test[:5])
pred_labels = (pred > 0.5).astype(int).flatten()

print("\nPredicted:", pred_labels)
print("Actual   :", y_test[:5])

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.show()

word_index = imdb.get_word_index()

def predict_text(text):
    words = text.lower().split()
    seq = [word_index.get(w, 2) + 3 for w in words]
    seq = pad_sequences([seq], maxlen=MAX_LEN)
    p = model.predict(seq)[0][0]
    print("\nText:", text)
    print("Prediction:", "Positive" if p>0.5 else "Negative")

predict_text("This movie was amazing")