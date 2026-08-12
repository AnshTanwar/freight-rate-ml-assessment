import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('/Users/adda247/Desktop/spotter/train-test.csv')
df['date_dt'] = pd.to_datetime(df['date'])
df['month'] = df['date_dt'].dt.month
df['day_of_week'] = df['date_dt'].dt.dayofweek
df['day_of_month'] = df['date_dt'].dt.day
df['is_friday'] = (df['day_of_week'] == 4).astype(int)
df['is_monday'] = (df['day_of_week'] == 0).astype(int)
df['is_eom'] = (df['day_of_month'] >= 28).astype(int)
df['rate_per_mile'] = df['posted_rate'] / df['distance']
df['weight_abs'] = df['weight'].abs()

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['eq_code'] = le.fit_transform(df['equipment'])

# Drop NaN rows for residualization
df_clean = df.dropna(subset=['distance','market_index','eq_code','posted_rate'])
X_base = df_clean[['distance','market_index','eq_code']].values
y = df_clean['posted_rate'].values
lr = LinearRegression().fit(X_base, y)
df_clean = df_clean.copy()
df_clean['rate_resid'] = y - lr.predict(X_base)
# Map back
df = df.merge(df_clean[['load_id','rate_resid']], on='load_id', how='left')

print("="*60)
print("10. HOLIDAY / END-OF-MONTH EFFECTS")
print("="*60)

print(f"\nResidual rates (after controlling for distance, market_index, equipment):")
print(f"Friday residual: ${df[df['is_friday']==1]['rate_resid'].mean():.2f}")
print(f"Monday residual: ${df[df['is_monday']==1]['rate_resid'].mean():.2f}")
print(f"Tue-Thu residual: ${df[(df['day_of_week']>=1) & (df['day_of_week']<=3)]['rate_resid'].mean():.2f}")
print(f"End-of-month residual: ${df[df['is_eom']==1]['rate_resid'].mean():.2f}")
print(f"Mid-month residual: ${df[df['is_eom']==0]['rate_resid'].mean():.2f}")

for label, mask in [('Friday', df['is_friday']==1), ('Monday', df['is_monday']==1), ('EOM', df['is_eom']==1)]:
    group1 = df[mask]['rate_resid'].dropna()
    group2 = df[~mask]['rate_resid'].dropna()
    t, p = stats.ttest_ind(group1, group2)
    print(f"\n{label} vs rest: mean_diff=${group1.mean() - group2.mean():.2f}, t={t:.3f}, p={p:.6f}")

dow_map = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri', 5:'Sat', 6:'Sun'}
print(f"\nResidual by day of week:")
for dow, name in dow_map.items():
    sub = df[df['day_of_week'] == dow]
    if len(sub) > 0:
        print(f"  {name}: resid=${sub['rate_resid'].mean():.2f} (n={len(sub)})")

# Additional: Quote signal formula deep dive
print("\n" + "="*60)
print("ADDITIONAL: Quote signal formula - check if QS * dist * MI = rate")
print("="*60)
df['reconstructed'] = df['quote_signal'] * df['distance'] * df['market_index']
diff = (df['reconstructed'] - df['posted_rate']).abs()
print(f"Mean abs diff (QS * dist * MI vs rate): ${diff.mean():.4f}")
print(f"Max diff: ${diff.max():.4f}")
print(f"Exact match (<$0.01): {(diff < 0.01).mean()*100:.2f}%")
print(f"Close match (<$1): {(diff < 1).mean()*100:.2f}%")
print(f"\nCorr(QS, rate): {df['quote_signal'].corr(df['posted_rate']):.4f}")
print(f"Corr(QS, rate/dist): {df['quote_signal'].corr(df['posted_rate']/df['distance']):.4f}")
print(f"Corr(QS, rate/MI): {df['quote_signal'].corr(df['posted_rate']/df['market_index']):.4f}")
print(f"Corr(QS, rate/(dist*MI)): {df['quote_signal'].corr(df['posted_rate']/(df['distance']*df['market_index'])):.4f}")

# Compute actual formula ratio
df['qs_ratio'] = df['quote_signal'] / (df['posted_rate'] / (df['distance'] * df['market_index']))
print(f"\nquote_signal / (rate/(dist*MI)) distribution:")
print(df['qs_ratio'].describe())

# Maybe QS has a different base rate component?
# Check if QS encodes market conditions vs standard rate
print(f"\nQuote signal vs rate per mile:")
print(f"Corr(QS, RPM): {df['quote_signal'].corr(df['rate_per_mile']):.4f}")
print(f"Corr(QS, market_index): {df['quote_signal'].corr(df['market_index']):.4f}")

# Daily quote signal variation
daily_qs = df.groupby('date')['quote_signal'].agg(['mean','std','min','max'])
print(f"\nDaily quote signal stats:")
print(daily_qs.describe())

# Corr between daily mean MI and daily mean QS
daily_mi = df.groupby('date')['market_index'].mean()
daily_qs_mean = df.groupby('date')['quote_signal'].mean()
print(f"\nCorr(daily mean MI, daily mean QS): {daily_mi.corr(daily_qs_mean):.4f}")
print(f"Corr(daily mean MI, daily mean rate): {daily_mi.corr(df.groupby('date')['posted_rate'].mean()):.4f}")

# Check market index by city/route
print("\n" + "="*60)
print("MARKET INDEX: Is it per city-pair-date?")
print("="*60)
# Check if same city-pair on same day has same MI
df['route_date'] = df['pickup'] + '|' + df['delivery'] + '|' + df['date']
rd_mi = df.groupby('route_date')['market_index'].agg(['nunique','std'])
print(f"Route-date combos: {len(rd_mi)}")
print(f"With varying MI: {(rd_mi['nunique'] > 1).sum()}")
# So MI is truly per load, not per day/route
# Check if MI correlates with weight or equipment within same day
corr_mi_weight = df.groupby('date').apply(lambda x: x['market_index'].corr(x['weight_abs']))
print(f"\nCorr(MI, weight) within day - distribution:")
print(corr_mi_weight.describe())
corr_mi_dist = df.groupby('date').apply(lambda x: x['market_index'].corr(x['distance']))
print(f"\nCorr(MI, distance) within day - distribution:")
print(corr_mi_dist.describe())

# EXTRA: Check if quote_signal is pre-computed from a different formula
# Maybe QS = rate / (distance * base_rate) where base_rate varies by equipment?
for eq in df['equipment'].unique():
    sub = df[df['equipment'] == eq].copy()
    # Infer the divisor: rate / QS / distance
    sub['implied_factor'] = sub['posted_rate'] / (sub['quote_signal'] * sub['distance'])
    print(f"\n{eq} - implied factor (rate / QS / dist):")
    print(sub['implied_factor'].describe())
    print(f"  Corr with market_index: {sub['implied_factor'].corr(sub['market_index']):.4f}")
    print(f"  Corr with date_month: {sub['implied_factor'].corr(sub['month']):.4f}")
