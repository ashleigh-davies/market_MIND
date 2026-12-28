# market_MIND

Applying methods from my PhD on brain similarity networks (MIND) to daily stock data.

MIND estimates the similarity between two brain regions from the KL divergence between their multivariate feature distributions, using a k-nearest-neighbour estimator. Here, each stock is treated as a "region" and each trading day as a "vertex" with three features: log return, log rolling volatility and log volume relative to its recent median.

## What the analysis does

1. **Volatility and correlation:** rolling volatility by sector, the full correlation matrix, and the average pairwise correlation over time.
2. **PCA:** how much variance the first component ("the market") explains, loadings, and how that share changes over time.
3. **Correlation network:** a minimum spanning tree (Mantegna, 1999) and affinity propagation clustering, compared against sector labels.
4. **Market MIND:** MIND networks between stocks under three preprocessing pipelines:
   - z-scored features (standard MIND)
   - PCA rotation only (should match z-scored, since k-NN distances are rotation-invariant)
   - PCA whitening (removes covariance between features, which biases the k-NN KL estimator)
5. **Longitudinal market MIND:** one network per calendar year, tracking within- and between-sector similarity.

## Running it

Requires `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn` and `yfinance` (`pip install yfinance`).
The MIND functions are imported from `MIND_proj/neonatal_MIND/MIND_helpers.py`.

```
python market_analysis.py
```

The first run downloads prices from Yahoo Finance and caches them in `data/`. Figures are saved to `figures/`.

## Caveats

- **Survivorship bias:** the 30 stocks are large companies today, so firms that shrank or failed over the period are excluded.
- **Daily features are noisy,** and rolling-window features overlap between consecutive days, so samples are not independent.
- **Correlations are not stable over time,** so a network estimated over the full period averages over different regimes.
