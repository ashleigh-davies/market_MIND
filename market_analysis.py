# script to apply correlation, PCA, network and MIND analysis to daily stock returns
# import modules
import os
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score
from scipy.stats import spearmanr
sys.path.insert(0, '/Users/ashleighdavies/DataspellProjects/MIND_proj/')
sys.path.insert(0, '/Users/ashleighdavies/DataspellProjects/market_MIND/')
from neonatal_MIND.MIND_helpers import calculate_mind_network
from market_helpers import (load_prices, get_log_returns, get_rolling_volatility, get_mean_correlation,
                            get_pca, get_rolling_pc1_share, get_mst_edges, get_stock_feature_df,
                            zscore_features, pca_features, sector_order, within_between_sector)

# locate inputs / outputs
base_dir = '/Users/ashleighdavies/DataspellProjects/market_MIND'
data_dir = os.path.join(base_dir, 'data')
fig_dir = os.path.join(base_dir, 'figures')
os.makedirs(fig_dir, exist_ok=True)

# 30 large US stocks, 5 per sector, all listed for the whole period
# note: picking stocks that are large today introduces survivorship bias
sectors = {
    'AAPL': 'Tech', 'MSFT': 'Tech', 'NVDA': 'Tech', 'ORCL': 'Tech', 'CSCO': 'Tech',
    'JPM': 'Financials', 'BAC': 'Financials', 'GS': 'Financials', 'MS': 'Financials', 'WFC': 'Financials',
    'JNJ': 'Healthcare', 'PFE': 'Healthcare', 'MRK': 'Healthcare', 'UNH': 'Healthcare', 'ABT': 'Healthcare',
    'XOM': 'Energy', 'CVX': 'Energy', 'COP': 'Energy', 'SLB': 'Energy', 'EOG': 'Energy',
    'PG': 'Staples', 'KO': 'Staples', 'PEP': 'Staples', 'WMT': 'Staples', 'COST': 'Staples',
    'NEE': 'Utilities', 'DUK': 'Utilities', 'SO': 'Utilities', 'D': 'Utilities', 'AEP': 'Utilities',
}
tickers = sector_order(sectors)

close, volume = load_prices(tickers, start='2015-01-01', end='2026-12-01', data_dir=data_dir)
returns = get_log_returns(close)
print(f"Loaded {returns.shape[1]} stocks over {returns.shape[0]} trading days ({returns.index[0].date()} to {returns.index[-1].date()})")


# ---------------------------------------------------------------
# 1. volatility and correlation
# ---------------------------------------------------------------

# rolling volatility, averaged within each sector
volatility = get_rolling_volatility(returns, window=60)
sector_volatility = volatility.T.groupby(pd.Series(sectors)).mean().T

plt.figure(figsize=(12, 5))
for sector in sector_volatility.columns:
    plt.plot(sector_volatility.index, sector_volatility[sector], label=sector)
plt.ylabel('Annualised volatility (60-day)')
plt.title('Rolling volatility by sector', fontsize=20)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, '1a_sector_volatility.png'), dpi=200)
plt.show()

# full-period correlation matrix, sorted by sector
corr = returns.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="magma", xticklabels=True, yticklabels=True, cbar=True)
plt.title("Correlation of daily returns", fontsize=20)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, '1b_correlation_matrix.png'), dpi=200)
plt.show()

corr_within, corr_between = within_between_sector(corr, sectors)
print(f"Mean correlation within sectors: {corr_within:.2f}, between sectors: {corr_between:.2f}")

# average pairwise correlation over time - expect spikes in market stress (e.g. March 2020)
mean_corr = get_mean_correlation(returns, window=120)
print(f"Rolling mean correlation ranges from {mean_corr.min():.2f} ({mean_corr.idxmin().date()}) to {mean_corr.max():.2f} ({mean_corr.idxmax().date()})")


# ---------------------------------------------------------------
# 2. PCA
# ---------------------------------------------------------------

pca = get_pca(returns)
explained = pca.explained_variance_ratio_
print(f"PC1 explains {explained[0]*100:.1f}% of variance, first 5 PCs explain {explained[:5].sum()*100:.1f}%")

# loadings of the first three components - PC1 is usually 'the market', later PCs often separate sectors
loadings = pd.DataFrame(pca.components_[:3].T, index=tickers, columns=['PC1', 'PC2', 'PC3'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(range(1, 11), explained[:10] * 100)
axes[0].set_xlabel('Principal component')
axes[0].set_ylabel('Variance explained (%)')
axes[0].set_title('Scree plot', fontsize=16)
sns.heatmap(loadings, cmap='RdBu_r', center=0, ax=axes[1], yticklabels=True)
axes[1].set_title('Loadings', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, '2a_pca.png'), dpi=200)
plt.show()

# rolling share of variance explained by PC1, alongside rolling mean correlation
pc1_share = get_rolling_pc1_share(returns, window=250)

fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(pc1_share.index, pc1_share * 100, color='tab:blue', label='PC1 variance explained (250-day)')
ax1.set_ylabel('PC1 variance explained (%)', color='tab:blue')
ax2 = ax1.twinx()
ax2.plot(mean_corr.index, mean_corr, color='tab:orange', alpha=0.7, label='Mean pairwise correlation (120-day)')
ax2.set_ylabel('Mean pairwise correlation', color='tab:orange')
plt.title('How much stocks move together over time', fontsize=20)
fig.tight_layout()
plt.savefig(os.path.join(fig_dir, '2b_rolling_pc1.png'), dpi=200)
plt.show()


# ---------------------------------------------------------------
# 3. correlation network: minimum spanning tree and clustering
# ---------------------------------------------------------------

mst_edges = get_mst_edges(corr)
mst_edges['same_sector'] = [sectors[a] == sectors[b] for a, b in zip(mst_edges['stock_a'], mst_edges['stock_b'])]
print(f"{mst_edges['same_sector'].mean()*100:.0f}% of minimum spanning tree edges link stocks in the same sector")

# affinity propagation on the correlation matrix, as for MIND edge clustering
model = AffinityPropagation(affinity='precomputed', preference=np.median(corr.to_numpy()), random_state=42)
model.fit(corr.to_numpy())
corr_clusters = pd.Series(model.labels_, index=tickers)
print(f"Correlation clusters: {len(np.unique(model.labels_))}, agreement with sectors (adjusted Rand index): {adjusted_rand_score([sectors[t] for t in tickers], model.labels_):.2f}")


# ---------------------------------------------------------------
# 4. market MIND: each stock is a 'region', each trading day is a 'vertex'
# ---------------------------------------------------------------

feature_cols = ['log_return', 'log_volatility', 'log_volume_ratio']
feature_df = get_stock_feature_df(close, volume, vol_window=20)

# check covariance between the input features - the source of k-NN KL bias
print("Correlation between MIND input features (all stocks pooled):")
print(feature_df[feature_cols].corr().round(2))

# compare three preprocessing pipelines on the same data:
#   z-scored features (standard MIND), PCA rotation only, PCA whitened
pipelines = {
    'z-scored': zscore_features(feature_df, feature_cols),
    'PCA rotation': pca_features(feature_df, feature_cols, whiten=False),
    'PCA whitened': pca_features(feature_df, feature_cols, whiten=True),
}

MIND_networks = {}
for name, df in pipelines.items():
    MIND_networks[name] = calculate_mind_network(df, feature_cols, tickers)
    print(f"Computed {name} MIND network")

upper = np.triu_indices(len(tickers), k=1)
edges = {name: MIND.to_numpy()[upper] for name, MIND in MIND_networks.items()}

# rotation only should give (almost) identical edges, since Euclidean distances are preserved
print(f"Max difference between z-scored and rotated MIND edges: {np.abs(edges['z-scored'] - edges['PCA rotation']).max():.4f}")

# whitening changes the geometry of the local neighbourhoods
rho, _ = spearmanr(edges['z-scored'], edges['PCA whitened'])
print(f"Spearman correlation between z-scored and whitened MIND edges: {rho:.2f}")

for name, MIND in MIND_networks.items():
    mind_within, mind_between = within_between_sector(MIND, sectors)
    print(f"{name}: mean MIND {edges[name].mean():.3f}, within sectors {mind_within:.3f}, between sectors {mind_between:.3f}")

# does distributional similarity (MIND) capture something different from co-movement (correlation)?
rho_corr, _ = spearmanr(edges['PCA whitened'], corr.to_numpy()[upper])
print(f"Spearman correlation between whitened MIND edges and return correlations: {rho_corr:.2f}")

# mask the diagonal and use the same colour scale for both, so off-diagonal differences are visible
diag_mask = np.eye(len(tickers), dtype=bool)
vmin = min(edges['z-scored'].min(), edges['PCA whitened'].min())
vmax = max(edges['z-scored'].max(), edges['PCA whitened'].max())

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
for ax, name in zip(axes, ['z-scored', 'PCA whitened']):
    sns.heatmap(MIND_networks[name], mask=diag_mask, vmin=vmin, vmax=vmax, cmap="YlOrBr",
                xticklabels=True, yticklabels=True, cbar=True, ax=ax)
    ax.set_title(f"Market MIND ({name})", fontsize=20)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, '4a_market_MIND.png'), dpi=200)
plt.show()

plt.figure(figsize=(6, 6))
plt.scatter(edges['z-scored'], edges['PCA whitened'], s=10, alpha=0.6)
lims = [min(edges['z-scored'].min(), edges['PCA whitened'].min()), max(edges['z-scored'].max(), edges['PCA whitened'].max())]
plt.plot(lims, lims, 'k--', linewidth=1)
plt.xlabel('MIND edge (z-scored features)')
plt.ylabel('MIND edge (PCA whitened features)')
plt.title('Effect of whitening on MIND edges', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, '4b_whitening_effect.png'), dpi=200)
plt.show()


# ---------------------------------------------------------------
# 5. longitudinal market MIND: one network per calendar year
# ---------------------------------------------------------------

whitened_df = pipelines['PCA whitened']
yearly_summary = []

for year, year_df in whitened_df.groupby(whitened_df.index.year):
    if year_df.groupby('Label').size().min() < 100:  # skip partial years
        continue
    MIND_year = calculate_mind_network(year_df, feature_cols, tickers)
    mind_within, mind_between = within_between_sector(MIND_year, sectors)
    yearly_summary.append({'year': year,
                           'mean_MIND': MIND_year.to_numpy()[upper].mean(),
                           'within_sector': mind_within,
                           'between_sector': mind_between})
    print(f"{year}: mean MIND {yearly_summary[-1]['mean_MIND']:.3f}")

yearly_summary = pd.DataFrame(yearly_summary).set_index('year')

plt.figure(figsize=(10, 5))
plt.plot(yearly_summary.index, yearly_summary['within_sector'], marker='o', label='Within sector')
plt.plot(yearly_summary.index, yearly_summary['between_sector'], marker='o', label='Between sectors')
plt.ylabel('Mean MIND')
plt.title('Market MIND over time', fontsize=20)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, '5_MIND_over_time.png'), dpi=200)
plt.show()

yearly_summary.to_csv(os.path.join(base_dir, 'yearly_MIND_summary.csv'))
