import torch, torch.nn as nn, torch.optim as optim
import numpy as np, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# --- Load data ---
df = sns.load_dataset('titanic')
df = df[['survived','pclass','sex','age','sibsp','parch','fare']].dropna()
df['sex'] = df['sex'].map({'male':0,'female':1})

X = df.drop('survived', axis=1).values
y = df['survived'].values.reshape(-1,1)

# --- Split + scale ---
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = torch.FloatTensor(X_train)
y_train = torch.FloatTensor(y_train)
X_test = torch.FloatTensor(X_test)

# --- Model ---
model = nn.Sequential(
    nn.Linear(6,16),
    nn.ReLU(),
    nn.Linear(16,1),
    nn.Sigmoid()
)

loss_fn = nn.BCELoss()
opt = optim.Adam(model.parameters(), lr=0.01)

# --- Training ---
for _ in range(100):
    pred = model(X_train)
    loss = loss_fn(pred, y_train)

    opt.zero_grad()
    loss.backward()
    opt.step()

# --- Test ---
with torch.no_grad():
    preds = model(X_test).numpy()
    preds = (preds > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, preds))


# --- Predict function ---
def predict(pclass, sex, age, sibsp, parch, fare):
    sex = 0 if sex=='male' else 1
    x = np.array([[pclass, sex, age, sibsp, parch, fare]])
    x = torch.FloatTensor(scaler.transform(x))

    with torch.no_grad():
        p = model(x).item()

    print("Survival Probability:", round(p,4))
    print("Prediction:", "Survived" if p>0.5 else "Died")


# --- Test ---
predict(3,'male',22,1,0,7.25)
predict(1,'female',38,1,0,71.28)

from transformers import pipeline

classifier = pipeline("sentiment-analysis")
result = classifier("I absolutely love learning about artificial intelligence.")
print(result)
from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")
result = generator("The future of technology depends on", max_length=50)
print(result[0]['generated_text'])
from transformers import pipeline

qa_model = pipeline("question-answering")

context = """
JAX is a Python library designed for high-performance numerical computing.
It creates an updated version of NumPy that can run on TPUs and GPUs.
"""

question = "What can JAX run on?"

result = qa_model(question=question, context=context)
print(result)
import jax.numpy as jnp
from jax import grad

x = jnp.array([1., 2., 3.])

# 1. square
y1 = jnp.square(x)

# 2. sum
y2 = jnp.sum(y1)

# 3. mean
y3 = jnp.mean(x)

# 4. sin
y4 = jnp.sin(x)

# 5. gradient
f = lambda w: jnp.sum(w**2)
g = grad(f)(x)

print("square:", y1)
print("sum:", y2)
print("mean:", y3)
print("sin:", y4)
print("gradient:", g)
from keras.models import Sequential
from keras.layers import Dense
import numpy as np

X = np.array([[1],[2],[3]])
y = np.array([[1],[2],[3]])

# 1. Sequential
model = Sequential()

# 2. Dense
model.add(Dense(1, input_shape=(1,)))

# 3. compile
model.compile(optimizer='adam', loss='mse')

# 4. fit
model.fit(X, y, epochs=10, verbose=0)

# 5. predict
print(model.predict([[5]]))