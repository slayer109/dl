import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, GRU, Dense, Dropout
from tensorflow.keras.utils import get_file
import pandas as pd
import numpy as np

VOCAB_SIZE = 10000
MAX_LEN = 200

url = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
path = get_file("ag_news.csv", url)

df = pd.read_csv(path, header=None)
X = df[2]   # text
y = df[0] - 1   # labels (0–3)

tokenizer = Tokenizer(num_words=VOCAB_SIZE)
tokenizer.fit_on_texts(X)

X = pad_sequences(tokenizer.texts_to_sequences(X), maxlen=MAX_LEN)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

num_classes = int(np.max(y_train) + 1)

model = Sequential([
    Embedding(VOCAB_SIZE, 128),
    LSTM(64),#GRU(64)
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(X_train, y_train, epochs=2, validation_split=0.2)

loss, acc = model.evaluate(X_test, y_test)
print("LSTM Accuracy:", acc)

y_pred = model.predict(X_test).argmax(axis=1)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.legend(); plt.title("Accuracy"); plt.show()

plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.legend(); plt.title("Loss"); plt.show()

def predict(seq):
    p = model.predict(seq)[0]
    print("\nPrediction probs:", p)

predict(X_test[:1])