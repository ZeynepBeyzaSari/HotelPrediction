# =====================================================================
# ACM 465 · Artificial Intelligence · Weeks 12–13
# Adapted for: hotel_bookings.csv
#
# PART A  Keras 5-step classification workflow for is_canceled
#         (Tabular data -> Dense network, NOT CNN, as there are no pixel neighbours)
# PART B  LLMs and RAG: TF-IDF retrieval over 1,586 daily hotel logs
# PART C  Responsible AI: fairness check across booking countries & deposit_type
#
# Parts B and C do NOT need TensorFlow or an API key.
# Run in PyCharm cell by cell (# %%) or top to bottom.
# =====================================================================

# %%
# =====================================================================
# PART A · KERAS 5-STEP CLASSIFICATION: PREDICTING is_canceled
# =====================================================================
import os, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import confusion_matrix

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

CLASSES = ["Not Canceled (0)", "Canceled (1)"]

# ---------------------------------------------------------------- 1. data
df = pd.read_csv("hotel_bookings.csv")
df["arrival_date"] = pd.to_datetime(
    df["arrival_date_year"].astype(str) + "-" +
    df["arrival_date_month"].astype(str) + "-" +
    df["arrival_date_day_of_month"].astype(str),
    format="%Y-%B-%d"
)
df = df.sort_values("arrival_date").reset_index(drop=True)

num_features = [
    "lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes",
    "days_in_waiting_list", "required_car_parking_spaces",
    "total_of_special_requests"
]
cat_features = ["hotel", "market_segment", "customer_type", "deposit_type"]

cut = int(len(df) * 0.75)
y_train = df["is_canceled"].iloc[:cut].to_numpy()
y_test = df["is_canceled"].iloc[cut:].to_numpy()

# Numeric preprocessing learned on training data only
X_num_tr = df[num_features].iloc[:cut].copy()
X_num_te = df[num_features].iloc[cut:].copy()
med = X_num_tr.median()
scaler = StandardScaler().fit(X_num_tr.fillna(med))
Xn_tr = scaler.transform(X_num_tr.fillna(med))
Xn_te = scaler.transform(X_num_te.fillna(med))

# Categorical preprocessing learned on training data only
X_cat_tr = df[cat_features].iloc[:cut].fillna("Unknown")
X_cat_te = df[cat_features].iloc[cut:].fillna("Unknown")
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_cat_tr)
Xc_tr = ohe.transform(X_cat_tr)
Xc_te = ohe.transform(X_cat_te)

X_train = np.hstack([Xn_tr, Xc_tr]).astype("float32")
X_test = np.hstack([Xn_te, Xc_te]).astype("float32")

print("A.1 train:", X_train.shape, "| test:", X_test.shape)
print(f"    canceled share: train {y_train.mean()*100:.1f}% | test {y_test.mean()*100:.1f}%")
# Baseline: always predict the majority class (0 = Not Canceled)
base_acc = (y_test == 0).mean()
print(f"    baseline accuracy (always predict Not Canceled): {base_acc:.4f}")

# ---------------------------------------------------------------- 2. build model
# Binary classification -> sigmoid output (0 to 1 probability) + binary_crossentropy
model = keras.Sequential([
    keras.Input(shape=(X_train.shape[1],)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])

# ---------------------------------------------------------------- 3. compile
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# ---------------------------------------------------------------- 4. fit
h = model.fit(X_train, y_train, epochs=15, batch_size=512,
              validation_split=0.1, verbose=2)

# ---------------------------------------------------------------- 5. evaluate
loss_t, acc_t = model.evaluate(X_test, y_test, verbose=0)
print(f"\nA.5 NN     test accuracy {acc_t:.4f}  loss {loss_t:.4f}  params {model.count_params():,}")
print(f"    Baseline test accuracy {base_acc:.4f}")

# Where does the model go wrong?
proba = model.predict(X_test, verbose=0).ravel()
pred = (proba >= 0.5).astype(int)
cm = confusion_matrix(y_test, pred, labels=[0, 1])

print("\nPer-class accuracy:")
for i, name in enumerate(CLASSES):
    print(f"  {name:18s} {cm[i, i] / cm[i].sum():.3f}")

wrong = np.where(pred != y_test)[0]
conf = np.where(pred == 1, proba, 1.0 - proba)   # confidence in predicted class
print(f"\nwrong predictions: {len(wrong)} of {len(y_test)}")
print("wrong with confidence > 0.90:", int((conf[wrong] > 0.90).sum()))

# One prediction, step by step
print(f"\nTest booking 0: true = {CLASSES[y_test[0]]} | "
      f"predicted = {CLASSES[pred[0]]} | P(canceled) = {proba[0]:.3f}")

# Save accuracy curve & confusion matrix plot for presentation
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(h.history["accuracy"], label="train")
ax[0].plot(h.history["val_accuracy"], label="validation")
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Accuracy")
ax[0].set_title("Cancellation classifier accuracy")
ax[0].legend()

ax[1].imshow(cm, cmap="Blues")
ax[1].set_xticks([0, 1]); ax[1].set_yticks([0, 1])
ax[1].set_xticklabels(["Not Canc.", "Canceled"])
ax[1].set_yticklabels(["Not Canc.", "Canceled"])
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("True")
ax[1].set_title("Confusion matrix (test set)")
for i in range(2):
    for j in range(2):
        ax[1].text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig("week12_cancel_nn.png", dpi=150)
plt.show()

# %%
# =====================================================================
# PART B · LLMs AND RAG ON DAILY HOTEL BOOKING LOGS
# =====================================================================
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

hotel_df = pd.read_csv("hotel_bookings.csv")
hotel_df["arrival_date"] = pd.to_datetime(
    hotel_df["arrival_date_year"].astype(str) + "-" +
    hotel_df["arrival_date_month"].astype(str) + "-" +
    hotel_df["arrival_date_day_of_month"].astype(str),
    format="%Y-%B-%d"
)

# ------------------------------------------------------------- 1. knowledge base
# One structured summary document per (arrival_date, hotel) pair -> 1,586 documents
daily = hotel_df.groupby(["arrival_date", "hotel"], as_index=False).agg(
    bookings=("is_canceled", "size"),
    canceled=("is_canceled", "sum"),
    mean_adr=("adr", "mean"),
    max_adr=("adr", "max"),
    non_refund=("deposit_type", lambda s: int((s == "Non Refund").sum())),
    parking=("required_car_parking_spaces", "sum"),
    repeated=("is_repeated_guest", "sum"),
    top_segment=("market_segment", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
)

docs = []
for row in daily.itertuples(index=False):
    rate = 100.0 * row.canceled / row.bookings
    flags = []
    if rate >= 50:
        flags.append("High cancellation day.")
    if row.canceled == 0:
        flags.append("Zero cancellations.")
    if row.mean_adr >= 150:
        flags.append("Peak price day.")
    flag_text = " ".join(flags)
    docs.append(
        f"{row.arrival_date:%Y-%m-%d} {row.hotel} log: {row.bookings} bookings, "
        f"{row.canceled} canceled ({rate:.1f}%), mean ADR {row.mean_adr:.1f} EUR, "
        f"max ADR {row.max_adr:.1f} EUR, {row.non_refund} non-refund deposits, "
        f"{row.parking} parking requests, {row.repeated} repeated guests, "
        f"top segment {row.top_segment}. {flag_text}".strip()
    )

print("B.1 documents in the knowledge base:", len(docs))

# ------------------------------------------------------------- 2. retrieval with TF-IDF
vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
D = vec.fit_transform(docs)
print("    vocabulary size:", len(vec.vocabulary_))

def retrieve(question, k=4):
    q = vec.transform([question])
    s = cosine_similarity(q, D).ravel()
    top = np.argsort(s)[::-1][:k]
    return [(float(s[i]), docs[i]) for i in top]

THRESHOLD = 0.20

questions = [
    "Which City Hotel days had high cancellation rates and non-refund deposits?",
    "When were Resort Hotel peak price days with high ADR?",
    "Which days had zero cancellations and parking requests?",
    "Who is the general manager of the City Hotel?",          # not in our data
    "Which days had repeated guests?",
    "What will the price of airline tickets be next month?",  # unrelated
]
for q in questions:
    print("\nQ:", q)
    hits = retrieve(q)
    for s, d in hits:
        print(f"  {s:.3f}  {d}")
    if hits[0][0] < THRESHOLD:
        print("  -> best score below", THRESHOLD, ": answer 'not in the records'")

# How much does top-k miss? Count "High cancellation day." logs retrieved
is_high_cancel = np.array([("High cancellation day." in d) for d in docs])
print("\nHigh cancellation days in the knowledge base:", int(is_high_cancel.sum()))
for k in [4, 10, 40]:
    for q in ["Which City Hotel days had high cancellation rates and non-refund deposits?",
              "high cancellation day"]:
        s = cosine_similarity(vec.transform([q]), D).ravel()
        top = np.argsort(s)[::-1][:k]
        print(f"  k={k:2d}  '{q}': {int(is_high_cancel[top].sum())} of them retrieved")

# ------------------------------------------------------------- 3. the prompt (augmentation)
def build_prompt(question, k=4):
    hits = retrieve(question, k)
    context = "\n".join(f"[{i+1}] {d}" for i, (s, d) in enumerate(hits))
    return (
        "You are an assistant for a hotel revenue-management team.\n"
        "Answer ONLY from the records below. Cite record numbers like [1].\n"
        "If the records do not contain the answer, say: 'Not in the records.'\n\n"
        f"Records:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

prompt_ok = build_prompt(questions[0])
print("\n----- prompt to paste into a chat assistant -----\n" + prompt_ok)
with open("prompt_hotel_cancel.txt", "w", encoding="utf-8") as f:
    f.write(prompt_ok)
with open("prompt_hotel_manager.txt", "w", encoding="utf-8") as f:
    f.write(build_prompt(questions[3]))

# ------------------------------------------------------------- 4. typos break keyword search
docs_s = pd.Series(docs).str.lower()
for w in ["cancellation", "cancelation"]:
    print(f"logs containing '{w}':", int(docs_s.str.contains(w).sum()))

# %%
# =====================================================================
# PART C · RESPONSIBLE AI: A FAIRNESS CHECK
# =====================================================================
import pandas as pd
from scipy.stats import chi2_contingency

fair_df = pd.read_csv("hotel_bookings.csv")

# Compare cancellation rates across the top 8 countries (group fairness check)
top_countries = fair_df["country"].value_counts().head(8).index
top = fair_df[fair_df["country"].isin(top_countries)].copy()

rate = top.groupby("country").agg(
    bookings=("is_canceled", "size"),
    canceled=("is_canceled", "sum"),
    median_adr=("adr", "median"),
    non_refund_pct=("deposit_type", lambda s: round(100 * (s == "Non Refund").mean(), 1))
)
rate["cancel_rate_%"] = (100 * rate["canceled"] / rate["bookings"]).round(1)
print("\nC.1 Cancellation rate by top 8 countries:\n", rate.sort_values("bookings", ascending=False))

chi2, p, dof, _ = chi2_contingency(pd.crosstab(top["country"], top["is_canceled"]))
print(f"\nchi-square test (all bookings): chi2 = {chi2:.2f}, dof = {dof}, p = {p:.4e}")

print("\nCountry x Hotel (%):\n",
      (pd.crosstab(top["country"], top["hotel"], normalize="index") * 100).round(1))
print("\nCountry x Deposit Type (%):\n",
      (pd.crosstab(top["country"], top["deposit_type"], normalize="index") * 100).round(1))

# Confounding check: remove 'Non Refund' bookings (99.4% canceled overall)
no_nr = top[top["deposit_type"] != "Non Refund"]
r2 = no_nr.groupby("country").agg(
    bookings=("is_canceled", "size"),
    cancel_rate_pct=("is_canceled", lambda s: round(100 * s.mean(), 1))
).sort_values("bookings", ascending=False)
print("\nC.2 Cancellation rate WITHOUT Non-Refund deposits:\n", r2)

chi2_nr, p_nr, dof_nr, _ = chi2_contingency(pd.crosstab(no_nr["country"], no_nr["is_canceled"]))
print(f"chi-square test (no Non-Refund): chi2 = {chi2_nr:.2f}, dof = {dof_nr}, p = {p_nr:.4e}")

# Note: also check cancellation rate by hotel type & loyalty status
print("\nC.3 Cancellation rate by hotel:",
      (fair_df.groupby("hotel")["is_canceled"].mean() * 100).round(1).to_dict())
print("    Cancellation rate by repeated guest:",
      (fair_df.groupby("is_repeated_guest")["is_canceled"].mean() * 100).round(1).to_dict())
print("\nPrivacy reminder (KVKK/GDPR): Never paste customer nationality/booking rows "
      "into unapproved public AI tools, and evaluate whether country acts as a proxy.")