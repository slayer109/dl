import tensorflow as tf
import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, Dense, GlobalAveragePooling1D, MultiHeadAttention
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input

# --- Params ---
VOCAB_SIZE = 10000
MAX_LEN = 200

# --- Load Dataset ---
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)

X_train = pad_sequences(X_train, maxlen=MAX_LEN)
X_test = pad_sequences(X_test, maxlen=MAX_LEN)

# --- Model ---
inputs = Input(shape=(MAX_LEN,))
x = Embedding(VOCAB_SIZE, 64)(inputs)

# simple attention
attn = MultiHeadAttention(num_heads=2, key_dim=32)(x, x)
x = attn + x  # skip connection

x = GlobalAveragePooling1D()(x)
x = Dense(64, activation='relu')(x)
outputs = Dense(1, activation='sigmoid')(x)

model = Model(inputs, outputs)

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- Train ---
model.fit(X_train, y_train, epochs=3, validation_split=0.2)

# --- Test ---
loss, acc = model.evaluate(X_test, y_test)
print("Accuracy:", acc)

# --- ONE FINAL CUSTOM OUTPUT ---
sample = X_test[:1]
pred = model.predict(sample)[0][0]

print("\nFinal Prediction:")
print("Positive" if pred > 0.5 else "Negative")