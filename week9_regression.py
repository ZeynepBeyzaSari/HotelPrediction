# =====================================================================
# ACM 465 · Yapay Zekâ · 9. Hafta Ödevi
# Regresyon: Otel rezervasyon verisinden günlük oda fiyatını (adr) tahmin etmek
# Girdi: hotel_bookings.csv
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix

# 1 · Veri, özellikler, hedef, zamana göre bölme -------------------------------
df = pd.read_csv('hotel_bookings.csv')

# Yıl, ay ve gün sütunlarını birleştirerek tarih sütunu oluştur ve zamana göre sırala
df['arrival_date'] = pd.to_datetime(
    df['arrival_date_year'].astype(str) + '-' +
    df['arrival_date_month'].astype(str) + '-' +
    df['arrival_date_day_of_month'].astype(str),
    format='%Y-%B-%d'
)
df = df.sort_values('arrival_date').reset_index(drop=True)

# 15 sayısal girdi sütunu (ID, satır indeksi ve sonradan oluşan is_canceled hariç)
features = [
    'lead_time', 'arrival_date_week_number', 'arrival_date_day_of_month',
    'stays_in_weekend_nights', 'stays_in_week_nights',
    'adults', 'children', 'babies',
    'is_repeated_guest', 'previous_cancellations',
    'previous_bookings_not_canceled', 'booking_changes',
    'days_in_waiting_list', 'required_car_parking_spaces',
    'total_of_special_requests'
]

X, y = df[features], df['adr']
cut = int(len(df) * 0.75)                                  # ilk %75 -> eğitim, son %25 -> test
X_train, X_test = X.iloc[:cut].copy(), X.iloc[cut:].copy()
y_train, y_test = y.iloc[:cut], y.iloc[cut:]

# Medyanları YALNIZCA eğitim verisinden öğren ve eksikleri doldur
medians = X_train.median()
X_train, X_test = X_train.fillna(medians), X_test.fillna(medians)

print('1   train', len(y_train), '| test', len(y_test), '| mean train', round(y_train.mean(), 2),
      '| mean test', round(y_test.mean(), 2))

def report(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f'    {name:34s} RMSE {rmse:6.2f} | MAE {mean_absolute_error(y_true, y_pred):5.2f} | R2 {r2_score(y_true, y_pred):6.3f}')

# 2 · Temel model (baseline) ----------------------------------------------------
print('\n2   TEST results')
report('Baseline (training mean)', y_test, np.full(len(y_test), y_train.mean()))

# 3 · Tüm 15 girdiyle çoklu doğrusal regresyon ----------------------------------
lin_all = LinearRegression().fit(X_train, y_train)
report('Linear regression, 15 features', y_test, lin_all.predict(X_test))
report('  same model on TRAIN', y_train, lin_all.predict(X_train))

# 4 · Çoklu doğrusal bağlantı (Multicollinearity) -------------------------------
corr = X_train.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
drop = [c for c in upper.columns if (upper[c] > 0.90).any()]
keep = [f for f in features if f not in drop]
print('\n4   features dropped (|r| > 0.90):', len(drop), '| kept:', len(keep))

lin = LinearRegression().fit(X_train[keep], y_train)
report(f'Linear regression, {len(keep)} features', y_test, lin.predict(X_test[keep]))

sc = StandardScaler().fit(X_train[keep])
coef = pd.Series(LinearRegression().fit(sc.transform(X_train[keep]), y_train).coef_, index=keep)
print('    largest standardized coefficients:', coef.sort_values(key=abs, ascending=False).head(5).round(2).to_dict())

# 5 · Ağaçlar ve ormanlar -------------------------------------------------------
tree3 = DecisionTreeRegressor(max_depth=3, random_state=17).fit(X_train, y_train)
report('Decision tree, depth 3', y_test, tree3.predict(X_test))

tree = DecisionTreeRegressor(random_state=17).fit(X_train, y_train)
report('Decision tree, no limit', y_test, tree.predict(X_test))
report('  same tree on TRAIN', y_train, tree.predict(X_train))

forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=17, n_jobs=-1).fit(X_train, y_train)
pred = forest.predict(X_test)
report('Random forest, 15 features', y_test, pred)

imp = pd.Series(forest.feature_importances_, index=features).sort_values(ascending=False)
print('    most important features:', imp.head(5).round(3).to_dict())

# 6 · Zaman serisi çapraz doğrulama (5 katman) ----------------------------------
X_all = X.fillna(X.median())
tscv = TimeSeriesSplit(n_splits=5)
print('\n6   time-series cross-validation, RMSE per fold')

base = [np.sqrt(((y.iloc[te] - y.iloc[tr].mean()) ** 2).mean()) for tr, te in tscv.split(X_all)]
print(f'    {"Baseline":22s}', np.round(base, 2), '| mean', round(np.mean(base), 2))

for name, model, cols in [(f'Linear, {len(keep)} features', LinearRegression(), keep),
                          ('Tree, depth 3', DecisionTreeRegressor(max_depth=3, random_state=17), features),
                          ('Random forest', RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                                                  random_state=17, n_jobs=-1), features)]:
    s = -cross_val_score(model, X_all[cols], y, cv=tscv, scoring='neg_root_mean_squared_error')
    print(f'    {name:22s}', np.round(s, 2), '| mean', round(s.mean(), 2))

# 7 · Hataları yorumlamak -------------------------------------------------------
res = y_test.to_numpy() - pred
threshold = 50  # 50 EUR: ortalama oda fiyatının ~%50'si, gelir yönetimi için büyük sapma
print(f'\n7   mean residual', round(res.mean(), 2),
      f'| tests missed by more than {threshold} EUR:', int((np.abs(res) > threshold).sum()))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(y_test, pred, s=5, alpha=0.3)
ax[0].plot([0, 520], [0, 520], 'k--', lw=1)
ax[0].set_xlabel('Actual ADR (EUR)')
ax[0].set_ylabel('Predicted ADR (EUR)')
ax[0].set_title('Random forest: actual vs predicted')

ax[1].hist(res, bins=40)
ax[1].set_xlabel('Residual (actual - predicted, EUR)')
ax[1].set_title('Residuals (actual - predicted)')
plt.tight_layout()
plt.savefig('regression_plots.png', dpi=150)  # PDF raporu için grafiği proje klasörüne kaydeder
plt.show()

# 8 · İş sorusuna dönüş: normal fiyat bandı dışındaki rezervasyonlar için uyarı --
# Kabul edilebilir fiyat aralığı: 50 - 200 EUR
# (<50 EUR: maliyet altı / hatalı düşük fiyat; >200 EUR: onay gerektiren uç/lüks fiyat)
actual_out = ((y_test < 50) | (y_test > 200)).astype(int)
print('\n8   out-of-range bookings in the test period (outside 50-200 EUR):', int(actual_out.sum()))

for low, high in [(50, 200), (65, 185), (75, 170)]:
    warn = ((pred < low) | (pred > high)).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual_out, warn, labels=[0, 1]).ravel()
    print(f'    warn if prediction outside {low}-{high}: TP {tp} FP {fp} FN {fn} | recall {tp / (tp + fn):.2f}'
          f' | precision {tp / max(tp + fp, 1):.2f}')

print('    range of predictions:', round(pred.min(), 1), '-', round(pred.max(), 1))