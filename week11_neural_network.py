# =====================================================================
# ACM 465 · Artificial Intelligence · Week 11
# Introduction to deep learning: how a network learns, and a first network
# Adapted for: hotel_bookings.csv (target: adr)
# One-time setup in PyCharm Terminal:   python -m pip install tensorflow
# =====================================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # harmless CPU info messages off

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================================
# PART 1 · ONE NEURON, LEARNING BY GRADIENT DESCENT (only NumPy)
# =====================================================================
rng = np.random.default_rng(17)
x = rng.uniform(-3, 3, 100)
y = 2 * x + 1 + rng.normal(0, 0.3, 100)

w, b = 0.0, 0.0
lr = 0.05
history = []
for epoch in range(1, 101):
    y_hat = w * x + b
    error = y_hat - y
    loss = np.mean(error ** 2)
    grad_w = 2 * np.mean(error * x)
    grad_b = 2 * np.mean(error)
    w -= lr * grad_w
    b -= lr * grad_b
    history.append(loss)
    if epoch in (1, 5, 20, 100):
        print(f"1   epoch {epoch:3d}: loss {loss:7.3f} | w {w:5.2f} | b {b:5.2f}")

# =====================================================================
# PART 2 · A FIRST NEURAL NETWORK ON THE HOTEL DATA (Keras)
# =====================================================================
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

keras.utils.set_random_seed(17)

df = pd.read_csv("hotel_bookings.csv")
df["arrival_date"] = pd.to_datetime(
    df["arrival_date_year"].astype(str) + "-" +
    df["arrival_date_month"].astype(str) + "-" +
    df["arrival_date_day_of_month"].astype(str),
    format="%Y-%B-%d"
)
df = df.sort_values("arrival_date").reset_index(drop=True)

# Same 15 numeric features and 75%/25% chronological split as Week 9
features = [
    "lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes",
    "days_in_waiting_list", "required_car_parking_spaces",
    "total_of_special_requests"
]

cut = int(len(df) * 0.75)
X_train = df[features].iloc[:cut].copy()
X_test = df[features].iloc[cut:].copy()
y_train = df["adr"].iloc[:cut].to_numpy()
y_test = df["adr"].iloc[cut:].to_numpy()

med = X_train.median()
X_train, X_test = X_train.fillna(med), X_test.fillna(med)

scaler = StandardScaler().fit(X_train)
Xs_train, Xs_test = scaler.transform(X_train), scaler.transform(X_test)

y_mean, y_std = y_train.mean(), y_train.std()
ys_train = (y_train - y_mean) / y_std
print(f"\n2.0 train {len(y_train)} | test {len(y_test)} | "
      f"y_mean {y_mean:.2f} | y_std {y_std:.2f} | train max adr {y_train.max():.1f}")

# 2.1 · Build: 15 inputs -> 32 -> 16 -> 1 output (regression)
model = keras.Sequential([
    keras.Input(shape=(len(features),)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1)
])
model.summary()

# 2.2 · Compile
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")

# 2.3 · Train: 60 epochs, batch_size=512 (last 20% of train kept for validation)
hist = model.fit(Xs_train, ys_train, epochs=60, batch_size=512,
                 validation_split=0.2, verbose=0)
tl, vl = hist.history["loss"], hist.history["val_loss"]
best = int(np.argmin(vl)) + 1
print(f"\n2.3 epoch 1: train loss {tl[0]:.3f} | val loss {vl[0]:.3f}")
print(f"    best val loss {min(vl):.3f} at epoch {best} | "
      f"epoch 60: train {tl[-1]:.3f}, val {vl[-1]:.3f}")

def rmse_r2(pred):
    return np.sqrt(mean_squared_error(y_test, pred)), r2_score(y_test, pred)

pred60 = model.predict(Xs_test, verbose=0).ravel() * y_std + y_mean
print("    test after 60 epochs: RMSE %.2f | R2 %.3f" % rmse_r2(pred60))

plt.figure(figsize=(7, 4))
plt.plot(tl, label="training loss")
plt.plot(vl, label="validation loss")
plt.axvline(best - 1, color="grey", linestyle="--", lw=1, label=f"best val epoch ({best})")
plt.xlabel("epoch")
plt.ylabel("MSE (scaled ADR)")
plt.title("Week 11: Neural network loss on hotel bookings")
plt.legend()
plt.tight_layout()
plt.savefig("week11_loss_curve.png", dpi=150)
plt.show()

# 2.4 · Early stopping: stop when validation loss stops improving
keras.utils.set_random_seed(17)
model2 = keras.Sequential([
    keras.Input(shape=(len(features),)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1)
])
model2.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=15, restore_best_weights=True
)
hist2 = model2.fit(Xs_train, ys_train, epochs=60, batch_size=512,
                   validation_split=0.2, callbacks=[stop], verbose=0)
pred_es = model2.predict(Xs_test, verbose=0).ravel() * y_std + y_mean
print("\n2.4 early stopping ran", len(hist2.history["loss"]), "epochs")
print("    test with early stopping: RMSE %.2f | R2 %.3f" % rmse_r2(pred_es))
print("    for comparison (week 9): baseline 62.50 | linear 15 features 55.56 | random forest 45.17")
print("    parameters to learn:", model2.count_params())