# market_MIND

Applying MIND method designed for cortical similarity networks to daily stock data.

MIND estimates the similarity between two cortical surface regions based on inverse KL divergence between their multivariate feature distributions, using a k-nearest-neighbour estimation. Here, each stock is treated as a node of interest, and each trading day as a sample at which feature values are taken: log return, log rolling volatility and log volume relative to its recent median.

## Analysis Outline

1. **Volatility and correlation:** rolling volatility by sector, full correlation matrix, and average pairwise correlation between different stocks over time.
2. **PCA:** how much variance the first component ("the market") explains, loadings, and how that share changes over time.
3. **Correlation network:** a minimum spanning tree (Mantegna, 1999) and affinity propagation clustering, compared against sector labels.
4. **Market MIND:** MIND networks (Sebenius, 2023) between stocks
5. **Longitudinal market MIND:** one network per calendar year, tracking within- and between-sector similarity.
6. **Catch22 feature PCA:** extraction of catch22 time series features for each stock, and PCA to identify key dimensions of variation between stock trajectories.

## Requirements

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

## Acknowledgements

The MIND method and the k-NN KL divergence code used here come from the original MIND repository by Isaac Sebenius: [github.com/isebenius/MIND](https://github.com/isebenius/MIND)
This leverages the Perez-Cruz method for k-NN estimation of KL divergence: [https://doi.org/10.1109/ISIT.2008.4595271]

 1. Sebenius, I., Seidlitz, J., Warrier, V. et al. Robust estimation of cortical similarity networks from brain MRI. *Nature Neuroscience* 26, 1461–1471 (2023). https://doi.org/10.1038/s41593-023-01376-7
2. Perez-Cruz, F. Kullback-Leibler divergence estimation of continuous distributions. *2008 IEEE International Symposium on Information Theory*, 1666–1670 (2008) https://doi.org/10.1109/isit.2008.4595271
