import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('/Users/adda247/Desktop/spotter/train-test.csv')
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nBasic stats:")
print(df[['distance','weight','market_index','quote_signal','posted_rate']].describe())
print(f"\nEquipment counts:\n{df['equipment'].value_counts()}")
print(f"\nNegative weight count: {(df['weight'] < 0).sum()}")
print(f"\nDate range: {df['date'].min()} to {df['date'].max()}")

# ============================================================
# 1. Quote signal formula check
# ============================================================
print("\n" + "="*60)
print("1. QUOTE SIGNAL FORMULA CHECK")
print("="*60)

# Compute rate / (distance * market_index)
df['rate_dist_mi'] = df['posted_rate'] / (df['distance'] * df['market_index'])

for eq in df['equipment'].unique():
    sub = df[df['equipment'] == eq]
    corr = sub['quote_signal'].corr(sub['rate_dist_mi'])
    # Check exact match
    diff = (sub['quote_signal'] - sub['rate_dist_mi']).abs()
    exact_pct = (diff < 0.001).mean() * 100
    print(f"{eq}: corr(quote_signal, rate/(dist*mi))={corr:.6f}, exact_match%={exact_pct:.2f}%")
    print(f"  mean(quote_signal)={sub['quote_signal'].mean():.4f}, mean(rate_dist_mi)={sub['rate_dist_mi'].mean():.4f}")

# ============================================================
# 2. Market index daily structure
# ============================================================
print("\n" + "="*60)
print("2. MARKET INDEX DAILY STRUCTURE")
print("="*60)

daily_mi = df.groupby('date')['market_index'].agg(['mean','std','min','max','nunique'])
print(f"Days with std>0: {(daily_mi['std'] > 0).sum()} / {len(daily_mi)}")
print(f"Days with multiple unique MI values: {(daily_mi['nunique'] > 1).sum()}")
print(f"Max std per day: {daily_mi['std'].max():.6f}")
print(f"Sample days with variation:\n{daily_mi[daily_mi['nunique'] > 1].head(10)}")

# If it varies, check if it varies by city
days_vary = daily_mi[daily_mi['nunique'] > 1].index.tolist()
if len(days_vary) > 0:
    sub = df[df['date'].isin(days_vary[:5])]
    for d in days_vary[:3]:
        day_df = df[df['date'] == d]
        print(f"\nDate {d}: {day_df['market_index'].nunique()} unique MI values, by equipment:")
        print(day_df.groupby('equipment')['market_index'].nunique())
        print(day_df.groupby('pickup')['market_index'].nunique().sort_values(ascending=False).head(5))

# ============================================================
# 3. Distance vs Haversine
# ============================================================
print("\n" + "="*60)
print("3. DISTANCE vs HAVERSINE")
print("="*60)

def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8  # Earth radius in miles
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

df['haversine'] = haversine(df['pickup_lat'], df['pickup_lon'], df['delivery_lat'], df['delivery_lon'])
df['dist_ratio'] = df['distance'] / df['haversine']

print(f"dist/haversine stats:")
print(df['dist_ratio'].describe())
print(f"\nPercentile distribution:")
for p in [10, 25, 50, 75, 90, 95, 99]:
    print(f"  {p}th pct: {df['dist_ratio'].quantile(p/100):.4f}")

# Routes where distance >> haversine (ratio > 1.5)
detour = df[df['dist_ratio'] > 1.5]
print(f"\nLoads with dist/haversine > 1.5: {len(detour)} ({len(detour)/len(df)*100:.2f}%)")
print(f"Top detour routes:")
print(detour.groupby(['pickup','delivery'])['dist_ratio'].mean().sort_values(ascending=False).head(10))

# Near-zero haversine (same city origin/destination issue)
same_city = df[df['haversine'] < 10]
print(f"\nLoads with haversine < 10 miles: {len(same_city)}")

# ============================================================
# 4. Negative weight anomaly
# ============================================================
print("\n" + "="*60)
print("4. NEGATIVE WEIGHT ANOMALY")
print("="*60)

df['weight_abs'] = df['weight'].abs()
df['is_neg_weight'] = df['weight'] < 0
df['rate_per_mile'] = df['posted_rate'] / df['distance']

# Distance buckets
df['dist_bucket'] = pd.cut(df['distance'], bins=[0, 200, 500, 1000, 2000, 5000], labels=['0-200','200-500','500-1000','1000-2000','2000+'])

for eq in df['equipment'].unique():
    sub = df[df['equipment'] == eq]
    neg = sub[sub['is_neg_weight']]
    pos = sub[~sub['is_neg_weight']]
    if len(neg) > 0:
        print(f"\n{eq}:")
        print(f"  Negative weight count: {len(neg)}")
        print(f"  Neg weight RPM: {neg['rate_per_mile'].mean():.4f} ± {neg['rate_per_mile'].std():.4f}")
        print(f"  Pos weight RPM: {pos['rate_per_mile'].mean():.4f} ± {pos['rate_per_mile'].std():.4f}")
        print(f"  RPM difference: {neg['rate_per_mile'].mean() - pos['rate_per_mile'].mean():.4f}")
        # t-test
        t, p = stats.ttest_ind(neg['rate_per_mile'], pos['rate_per_mile'])
        print(f"  t-test p-value: {p:.6f}")

# Within same dist_bucket and equipment
print("\nNeg vs Pos weight RPM by equipment+dist_bucket:")
for eq in df['equipment'].unique():
    for bucket in df['dist_bucket'].cat.categories:
        sub = df[(df['equipment']==eq) & (df['dist_bucket']==bucket)]
        neg = sub[sub['is_neg_weight']]
        pos = sub[~sub['is_neg_weight']]
        if len(neg) >= 5 and len(pos) >= 5:
            diff = neg['rate_per_mile'].mean() - pos['rate_per_mile'].mean()
            print(f"  {eq} {bucket}: neg_rpm={neg['rate_per_mile'].mean():.3f}, pos_rpm={pos['rate_per_mile'].mean():.3f}, diff={diff:.3f} (n_neg={len(neg)})")

# ============================================================
# 5. Quote signal and short haul
# ============================================================
print("\n" + "="*60)
print("5. QUOTE SIGNAL AND SHORT HAUL (distance < 200)")
print("="*60)

short = df[df['distance'] < 200]
print(f"Short haul loads (<200 miles): {len(short)}")
pct_high_qs = (short['quote_signal'] > 3.0).mean() * 100
print(f"% with quote_signal > 3.0: {pct_high_qs:.2f}%")
print(f"Overall % with quote_signal > 3.0: {(df['quote_signal'] > 3.0).mean()*100:.2f}%")

# For high QS short haul, what's the rate formula?
sh_high = short[short['quote_signal'] > 3.0]
sh_low = short[short['quote_signal'] <= 3.0]
print(f"\nHigh QS (>3) short haul:")
print(f"  Count: {len(sh_high)}")
print(f"  Mean rate: ${sh_high['posted_rate'].mean():.2f}")
print(f"  Mean distance: {sh_high['distance'].mean():.1f} miles")
print(f"  Mean RPM: {sh_high['rate_per_mile'].mean():.4f}")
print(f"\nLow QS (<=3) short haul:")
print(f"  Count: {len(sh_low)}")
print(f"  Mean rate: ${sh_low['posted_rate'].mean():.2f}")
print(f"  Mean distance: {sh_low['distance'].mean():.1f} miles")
print(f"  Mean RPM: {sh_low['rate_per_mile'].mean():.4f}")

# By equipment
print("\nShort haul QS > 3.0 by equipment:")
for eq in df['equipment'].unique():
    sub = short[short['equipment'] == eq]
    pct = (sub['quote_signal'] > 3.0).mean() * 100
    print(f"  {eq}: {pct:.2f}% ({(sub['quote_signal'] > 3.0).sum()} / {len(sub)})")

# ============================================================
# 6. Temporal rate trend per route
# ============================================================
print("\n" + "="*60)
print("6. TEMPORAL RATE TREND PER ROUTE")
print("="*60)

df['date_dt'] = pd.to_datetime(df['date'])
df['month'] = df['date_dt'].dt.month
df['route'] = df['pickup'] + ' -> ' + df['delivery']

route_counts = df.groupby('route').size()
routes_5plus = route_counts[route_counts >= 5].index.tolist()
print(f"Routes with 5+ appearances: {len(routes_5plus)}")

# For each such route, compute slope of rate vs month
slopes = []
for route in routes_5plus:
    sub = df[df['route'] == route].sort_values('month')
    if sub['month'].nunique() >= 2:
        slope, intercept, r, p, se = stats.linregress(sub['month'], sub['posted_rate'])
        slopes.append({'route': route, 'slope': slope, 'r': r, 'p': p, 'n': len(sub)})

slopes_df = pd.DataFrame(slopes)
print(f"Routes with 2+ months data: {len(slopes_df)}")
print(f"\nSlope distribution ($/month):")
print(slopes_df['slope'].describe())
print(f"Routes trending up (slope > 5): {(slopes_df['slope'] > 5).sum()}")
print(f"Routes trending down (slope < -5): {(slopes_df['slope'] < -5).sum()}")
print(f"Routes flat (-5 to 5): {((slopes_df['slope'] >= -5) & (slopes_df['slope'] <= 5)).sum()}")
print(f"\nMean monthly rate change: ${slopes_df['slope'].mean():.2f}")
print(f"Median monthly rate change: ${slopes_df['slope'].median():.2f}")

# Significant trends
sig = slopes_df[slopes_df['p'] < 0.05]
print(f"\nStatistically significant trends (p<0.05): {len(sig)} ({len(sig)/len(slopes_df)*100:.1f}%)")
print(f"Mean slope for significant routes: ${sig['slope'].mean():.2f}/month")

# Overall monthly trend
monthly = df.groupby('month')['posted_rate'].mean()
print(f"\nOverall monthly mean rate:")
print(monthly.to_string())

# ============================================================
# 7. City-pair asymmetry
# ============================================================
print("\n" + "="*60)
print("7. CITY-PAIR ASYMMETRY (A->B vs B->A)")
print("="*60)

df['sorted_route'] = df.apply(lambda x: '|'.join(sorted([x['pickup'], x['delivery']])), axis=1)
df['direction'] = df.apply(lambda x: 'forward' if x['pickup'] <= x['delivery'] else 'reverse', axis=1)

# Find pairs that appear in both directions
pair_dirs = df.groupby('sorted_route')['direction'].nunique()
bidirectional = pair_dirs[pair_dirs == 2].index.tolist()
print(f"Bidirectional route pairs: {len(bidirectional)}")

if len(bidirectional) > 0:
    bi_df = df[df['sorted_route'].isin(bidirectional)]

    asym_results = []
    for pair in bidirectional:
        sub = bi_df[bi_df['sorted_route'] == pair]
        fwd = sub[sub['direction'] == 'forward']['posted_rate']
        rev = sub[sub['direction'] == 'reverse']['posted_rate']
        if len(fwd) >= 1 and len(rev) >= 1:
            mean_fwd = fwd.mean()
            mean_rev = rev.mean()
            mean_rate = (mean_fwd + mean_rev) / 2
            asym_pct = abs(mean_fwd - mean_rev) / mean_rate
            asym_results.append({
                'pair': pair,
                'mean_fwd': mean_fwd,
                'mean_rev': mean_rev,
                'asym_abs': abs(mean_fwd - mean_rev),
                'asym_pct': asym_pct,
                'n_fwd': len(fwd),
                'n_rev': len(rev)
            })

    asym_df = pd.DataFrame(asym_results)
    print(f"\nAsymmetry statistics:")
    print(f"Mean |rate(A->B) - rate(B->A)| / mean(rate): {asym_df['asym_pct'].mean():.4f} ({asym_df['asym_pct'].mean()*100:.2f}%)")
    print(f"Median asymmetry: {asym_df['asym_pct'].median():.4f} ({asym_df['asym_pct'].median()*100:.2f}%)")
    print(f"Mean absolute rate difference: ${asym_df['asym_abs'].mean():.2f}")
    print(f"\nTop asymmetric routes:")
    print(asym_df.sort_values('asym_pct', ascending=False).head(10)[['pair','mean_fwd','mean_rev','asym_pct']].to_string())

# ============================================================
# 8. Equipment premium stability across distance buckets
# ============================================================
print("\n" + "="*60)
print("8. EQUIPMENT PREMIUM STABILITY")
print("="*60)

df['dist_bucket5'] = pd.cut(df['distance'], bins=[0, 200, 500, 1000, 1500, 2000, 5000],
                             labels=['<200','200-500','500-1k','1k-1.5k','1.5k-2k','>2k'])

pivot = df.groupby(['dist_bucket5','equipment'])['posted_rate'].mean().unstack()
print("Mean rate by distance bucket and equipment:")
print(pivot.to_string())

# Reefer vs Dry Van premium
if 'Reefer' in pivot.columns and 'Dry Van' in pivot.columns:
    premium = pivot['Reefer'] - pivot['Dry Van']
    print(f"\nReefer - Dry Van premium by distance bucket:")
    print(premium.to_string())
    print(f"\nOverall premium: ${premium.mean():.2f}")
    print(f"Premium std: ${premium.std():.2f}")
    print(f"Premium CV (std/mean): {premium.std()/premium.mean():.4f}")

# Rate per mile by equipment and bucket
print("\nRate-per-mile by equipment:")
rpm_pivot = df.groupby(['dist_bucket5','equipment'])['rate_per_mile'].mean().unstack()
print(rpm_pivot.to_string())

# ============================================================
# 9. Weight coefficient linear regression per equipment
# ============================================================
print("\n" + "="*60)
print("9. WEIGHT COEFFICIENT (LINEAR REGRESSION)")
print("="*60)

from sklearn.preprocessing import LabelEncoder

for eq in sorted(df['equipment'].unique()):
    sub = df[df['equipment'] == eq].copy()
    sub['weight_abs'] = sub['weight'].abs()
    sub = sub.dropna(subset=['distance','weight_abs','market_index','quote_signal','posted_rate'])

    X = sub[['distance','weight_abs','market_index','quote_signal']].values
    y = sub['posted_rate'].values

    # Add constant
    X_c = np.column_stack([np.ones(len(X)), X])

    # OLS
    try:
        result = np.linalg.lstsq(X_c, y, rcond=None)
        coeffs = result[0]

        # Compute residuals and std errors
        y_pred = X_c @ coeffs
        residuals = y - y_pred
        n, p = X_c.shape
        sigma2 = np.sum(residuals**2) / (n - p)
        cov = sigma2 * np.linalg.inv(X_c.T @ X_c)
        se = np.sqrt(np.diag(cov))
        t_stats = coeffs / se
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n-p))

        print(f"\n{eq} (n={len(sub)}):")
        names = ['intercept','distance','weight','market_index','quote_signal']
        for name, coef, s, t, pv in zip(names, coeffs, se, t_stats, p_values):
            sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            print(f"  {name}: {coef:.6f} (SE={s:.6f}, t={t:.2f}, p={pv:.4f}) {sig}")

        r2 = 1 - np.sum(residuals**2) / np.sum((y - y.mean())**2)
        print(f"  R²: {r2:.4f}")
    except Exception as e:
        print(f"  Error: {e}")

# ============================================================
# 10. Holiday/end-of-month effects
# ============================================================
print("\n" + "="*60)
print("10. HOLIDAY / END-OF-MONTH EFFECTS")
print("="*60)

df['day_of_week'] = df['date_dt'].dt.dayofweek  # 0=Mon, 4=Fri
df['day_of_month'] = df['date_dt'].dt.day
df['is_friday'] = (df['day_of_week'] == 4).astype(int)
df['is_monday'] = (df['day_of_week'] == 0).astype(int)
df['is_eom'] = (df['day_of_month'] >= 28).astype(int)

print(f"Day of week distribution:")
print(df['day_of_week'].value_counts().sort_index())
print(f"\n(0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri, 5=Sat, 6=Sun)")

# Raw rate differences
print(f"\nRaw mean rates:")
print(f"Friday: ${df[df['is_friday']==1]['posted_rate'].mean():.2f} (n={df['is_friday'].sum()})")
print(f"Monday: ${df[df['is_monday']==1]['posted_rate'].mean():.2f} (n={df['is_monday'].sum()})")
print(f"Mid-week (Tue-Thu): ${df[(df['day_of_week']>=1) & (df['day_of_week']<=3)]['posted_rate'].mean():.2f}")
print(f"End-of-month (day 28-31): ${df[df['is_eom']==1]['posted_rate'].mean():.2f} (n={df['is_eom'].sum()})")
print(f"Mid-month: ${df[df['is_eom']==0]['posted_rate'].mean():.2f} (n={df['is_eom'].sum()})")

# Control for distance and market_index via residuals from simple model
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder

# Residualize rate on distance + market_index + equipment
le = LabelEncoder()
df['eq_code'] = le.fit_transform(df['equipment'])
X_base = df[['distance','market_index','eq_code']].values
y = df['posted_rate'].values
lr = LinearRegression().fit(X_base, y)
df['rate_resid'] = y - lr.predict(X_base)

print(f"\nResidual rates (after controlling for distance, market_index, equipment):")
print(f"Friday residual: ${df[df['is_friday']==1]['rate_resid'].mean():.2f}")
print(f"Monday residual: ${df[df['is_monday']==1]['rate_resid'].mean():.2f}")
print(f"Mid-week residual: ${df[(df['day_of_week']>=1) & (df['day_of_week']<=3)]['rate_resid'].mean():.2f}")
print(f"End-of-month residual: ${df[df['is_eom']==1]['rate_resid'].mean():.2f}")
print(f"Mid-month residual: ${df[df['is_eom']==0]['rate_resid'].mean():.2f}")

# Significance tests
for label, mask in [('Friday', df['is_friday']==1), ('Monday', df['is_monday']==1),
                     ('EOM', df['is_eom']==1)]:
    group1 = df[mask]['rate_resid']
    group2 = df[~mask]['rate_resid']
    t, p = stats.ttest_ind(group1, group2)
    print(f"\n{label} vs rest: mean_diff=${group1.mean() - group2.mean():.2f}, t={t:.3f}, p={p:.6f}")

# Day of week detailed
print(f"\nResidual by day of week:")
dow_map = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri', 5:'Sat', 6:'Sun'}
for dow, name in dow_map.items():
    sub = df[df['day_of_week'] == dow]
    if len(sub) > 0:
        print(f"  {name}: resid=${sub['rate_resid'].mean():.2f} (n={len(sub)})")

print("\n" + "="*60)
print("ADDITIONAL: Overall correlation matrix with rate")
print("="*60)
corr_cols = ['distance', 'weight_abs', 'market_index', 'quote_signal', 'haversine', 'dist_ratio', 'posted_rate']
print(df[corr_cols].corr()['posted_rate'].sort_values(ascending=False).to_string())

print("\n" + "="*60)
print("ADDITIONAL: Quote signal formula verification")
print("="*60)
# Check other possible formulas
df['formula2'] = df['posted_rate'] / df['distance']
df['formula3'] = df['posted_rate'] / (df['distance'] ** 0.5)
print("Corr(QS, rate/dist):", df['quote_signal'].corr(df['formula2']))
print("Corr(QS, rate):", df['quote_signal'].corr(df['posted_rate']))
print("Corr(QS, market_index):", df['quote_signal'].corr(df['market_index']))

# Check if QS * distance * MI = rate
df['reconstructed_rate'] = df['quote_signal'] * df['distance'] * df['market_index']
recon_diff = (df['reconstructed_rate'] - df['posted_rate']).abs()
print(f"\nReconstructed rate (QS * dist * MI):")
print(f"Mean abs diff from actual rate: ${recon_diff.mean():.2f}")
print(f"Max abs diff: ${recon_diff.max():.2f}")
print(f"% exact match (<$0.01): {(recon_diff < 0.01).mean()*100:.2f}%")
print(f"% close (<$1): {(recon_diff < 1).mean()*100:.2f}%")

# Per equipment
for eq in df['equipment'].unique():
    sub = df[df['equipment'] == eq]
    diff = (sub['reconstructed_rate'] - sub['posted_rate']).abs()
    print(f"{eq}: mean_diff=${diff.mean():.4f}, %exact={( diff < 0.01).mean()*100:.2f}%")
