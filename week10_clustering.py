# =====================================================================
# ACM 465 · Artificial Intelligence · Week 10
# Clustering: finding hotel customer segments with k-means
# Input: hotel_bookings.csv
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

df = pd.read_csv('hotel_bookings.csv')
df['arrival_date'] = pd.to_datetime(
    df['arrival_date_year'].astype(str) + '-' +
    df['arrival_date_month'].astype(str) + '-' +
    df['arrival_date_day_of_month'].astype(str),
    format='%Y-%B-%d'
)
df = df.sort_values('arrival_date').reset_index(drop=True)

# 13 saf rezervasyon/müşteri özelliği (adr, is_canceled ve tarih sütunları hariç)
features = [
    'lead_time',
    'stays_in_weekend_nights', 'stays_in_week_nights',
    'adults', 'children', 'babies',
    'is_repeated_guest', 'previous_cancellations',
    'previous_bookings_not_canceled', 'booking_changes',
    'days_in_waiting_list', 'required_car_parking_spaces',
    'total_of_special_requests'
]

# 1 · Unsupervised: only the 13 features, no target and no date ----------------
X = df[features].fillna(df[features].median())
Z = StandardScaler().fit_transform(X)          # k-means mesafe kullanır: önce ölçekle
print('1   data for clustering:', Z.shape, '| adr, is_canceled and arrival_date are NOT used')

# 2 · How many clusters? Elbow (inertia) and silhouette ------------------------
rows = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=17).fit(Z)
    # 119.390 satırda belleği kilitlememek için sample_size=10000 kullanılır
    sil = silhouette_score(Z, km.labels_, sample_size=10000, random_state=17)
    rows.append((k, km.inertia_, sil))
choice = pd.DataFrame(rows, columns=['k', 'inertia', 'silhouette']).set_index('k')

print('\n2  ', choice.round(3).to_string().replace('\n', '\n    '))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(choice.index, choice['inertia'], marker='o')
ax[0].set_title('Elbow: inertia'); ax[0].set_xlabel('k')
ax[1].plot(choice.index, choice['silhouette'], marker='o')
ax[1].set_title('Silhouette (sampled)'); ax[1].set_xlabel('k')
plt.tight_layout()
plt.savefig('cluster_elbow_silhouette.png', dpi=150)
plt.show()

# 3 · Fit the final model (k=5: k=2 sonrası yerel silhouette zirvesi ve anlamlı segmentler)
k_final = 5
km = KMeans(n_clusters=k_final, n_init=10, random_state=17).fit(Z)
df['Cluster'] = km.labels_ + 1                 # 1 ... 5
print('\n3   cluster sizes:', df['Cluster'].value_counts().sort_index().to_dict())

# 4 · PCA: squeeze 13 dimensions into 2 to SEE the clusters --------------------
pca = PCA(n_components=2).fit(Z)
P = pca.transform(Z)
print('\n4   variance kept by 2 components:', pca.explained_variance_ratio_.round(3),
      '| together', round(pca.explained_variance_ratio_.sum(), 3))

# 119 bin noktayı temiz görebilmek için küçük nokta ve saydamlık (alpha)
plt.figure(figsize=(7, 5))
scatter = plt.scatter(P[:, 0], P[:, 1], c=df['Cluster'], cmap='tab10', s=4, alpha=0.25)
plt.xlabel('PC1'); plt.ylabel('PC2')
plt.title('Hotel bookings in two dimensions, coloured by cluster')
plt.colorbar(scatter, ticks=range(1, k_final + 1), label='Cluster')
plt.tight_layout()
plt.savefig('cluster_pca_2d.png', dpi=150)
plt.show()

# Kümülatif açıklanan varyans grafiği
pca_all = PCA().fit(Z)
cum_var = np.cumsum(pca_all.explained_variance_ratio_)
n_90 = int(np.argmax(cum_var >= 0.90) + 1)
print(f'    components needed for >=90% variance: {n_90} ({cum_var[n_90 - 1]:.3f})')

plt.figure(figsize=(6, 4))
plt.plot(range(1, len(features) + 1), cum_var, marker='o')
plt.axhline(0.90, color='r', linestyle='--', lw=1, label='90% threshold')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.title('PCA Cumulative Explained Variance')
plt.legend()
plt.tight_layout()
plt.savefig('cluster_pca_cumvar.png', dpi=150)
plt.show()

# 5 · Profile the clusters: bring back what k-means did NOT use ----------------
profile = df.groupby('Cluster').agg(
    bookings=('adr', 'size'),
    first=('arrival_date', 'min'),
    last=('arrival_date', 'max'),
    median_adr=('adr', 'median'),
    cancel_pct=('is_canceled', lambda s: s.mean() * 100),
    out_of_range_pct=('adr', lambda s: ((s < 50) | (s > 200)).mean() * 100)
)
profile['first'] = profile['first'].dt.date
profile['last'] = profile['last'].dt.date
print('\n5\n', profile.round(1).to_string())
print('\n    Resort Hotel share per cluster:',
      df.groupby('Cluster')['hotel'].apply(lambda g: round((g == 'Resort Hotel').mean(), 2)).to_dict())
print('    Non-Refund deposit share per cluster:',
      df.groupby('Cluster')['deposit_type'].apply(lambda g: round((g == 'Non Refund').mean(), 2)).to_dict())

# 6 · What makes each cluster different? Centres in standard deviations --------
centres = pd.DataFrame(km.cluster_centers_, columns=features, index=range(1, k_final + 1))
print()
for c in range(1, k_final + 1):
    top = centres.loc[c].sort_values(key=abs, ascending=False).head(3).round(1)
    print(f'6   cluster {c}:', top.to_dict())

# 7 · Clusters over time: seasonal mix across months ---------------------------
months_pct = pd.crosstab(df['arrival_date'].dt.to_period('M'), df['Cluster'], normalize='index') * 100
print('\n7   cluster share (%) per month\n', months_pct.round(1))

# 119 bin noktada düz scatter yerine aylık küme payları grafiği mevsimselliği net gösterir
months_pct.plot(kind='area', stacked=True, figsize=(10, 4), colormap='tab10', alpha=0.85)
plt.ylabel('Share of bookings (%)')
plt.xlabel('Arrival Month')
plt.title('How hotel customer segments shift over time')
plt.legend(title='Cluster', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.savefig('cluster_over_time.png', dpi=150)
plt.show()