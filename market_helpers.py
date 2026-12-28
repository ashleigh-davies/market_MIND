# helper functions for applying MIND-style analysis to daily stock data
# import modules
import os
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.decomposition import PCA


def load_prices(tickers, start, end, data_dir):

    '''
    Loads daily close prices and volumes, downloading them with yfinance the first time and caching them as .csv files

    Parameters:
        - tickers: list of ticker symbols
        - start, end: date strings, e.g. '2015-01-01'
        - data_dir: folder to save / load the cached .csv files
    '''

    close_path = os.path.join(data_dir, 'close.csv')
    volume_path = os.path.join(data_dir, 'volume.csv')

    # load cached data if it already exists (and isn't empty from a failed download)
    if os.path.exists(close_path) and os.path.exists(volume_path):
        close = pd.read_csv(close_path, index_col=0, parse_dates=True)
        volume = pd.read_csv(volume_path, index_col=0, parse_dates=True)
        if len(close) > 0 and all(ticker in close.columns for ticker in tickers):
            return close[tickers], volume[tickers]
        print("Cached data is empty or incomplete, downloading again")

    import time
    import yfinance as yf

    # download one ticker at a time - yfinance's parallel downloads can clash over its
    # timezone cache ('database is locked'). auto_adjust=True adjusts for splits and dividends
    close, volume = {}, {}

    for ticker in tickers:
        for attempt in range(3):
            raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
            if len(raw) > 0:
                close[ticker] = raw['Close'].squeeze()
                volume[ticker] = raw['Volume'].squeeze()
                break
            print(f" Retrying {ticker} (attempt {attempt + 2} of 3)")
            time.sleep(2)

    missing = [ticker for ticker in tickers if ticker not in close]
    if missing:
        raise Exception(f"Could not download {missing}. Nothing has been cached - try running again.")

    close = pd.DataFrame(close)[tickers]
    volume = pd.DataFrame(volume)[tickers]

    # drop days where any stock is missing
    keep = close.notna().all(axis=1) & volume.notna().all(axis=1)
    close, volume = close.loc[keep], volume.loc[keep]

    if len(close) == 0:
        raise Exception("No trading days with complete data for all stocks. Nothing has been cached.")

    os.makedirs(data_dir, exist_ok=True)
    close.to_csv(close_path)
    volume.to_csv(volume_path)

    return close, volume


def get_log_returns(close):

    # daily log returns, first row is lost
    return np.log(close / close.shift(1)).dropna()


def get_rolling_volatility(returns, window=60):

    # annualised rolling volatility (252 trading days per year)
    return returns.rolling(window).std() * np.sqrt(252)


def get_mean_correlation(returns, window=120):

    '''
    Average pairwise correlation between all stocks in a rolling window

    Parameters:
        - returns: dataframe of daily returns (days x stocks)
        - window: number of trading days in each window
    '''

    n_stocks = returns.shape[1]
    upper = np.triu_indices(n_stocks, k=1)
    mean_corr = {}

    for end_idx in range(window, len(returns) + 1):
        window_returns = returns.iloc[end_idx - window:end_idx]
        corr = np.corrcoef(window_returns.to_numpy().T)
        mean_corr[returns.index[end_idx - 1]] = corr[upper].mean()

    return pd.Series(mean_corr)


def get_pca(returns):

    '''
    PCA on z-scored returns. Returns the fitted PCA model so explained variance and loadings can be inspected
    '''

    z_returns = (returns - returns.mean()) / returns.std()
    pca = PCA()
    pca.fit(z_returns)

    return pca


def get_rolling_pc1_share(returns, window=250):

    # proportion of variance explained by the first principal component in a rolling window
    pc1_share = {}

    for end_idx in range(window, len(returns) + 1, 5):  # step of 5 days to keep it quick
        window_returns = returns.iloc[end_idx - window:end_idx]
        pca = get_pca(window_returns)
        pc1_share[returns.index[end_idx - 1]] = pca.explained_variance_ratio_[0]

    return pd.Series(pc1_share)


def get_mst_edges(corr):

    '''
    Minimum spanning tree of the correlation network (Mantegna 1999), using the distance d = sqrt(2(1 - rho))

    Parameters:
        - corr: correlation matrix as a dataframe (stocks x stocks)
    '''

    dist = np.sqrt(2 * (1 - corr.to_numpy()))
    np.fill_diagonal(dist, 0)

    mst = minimum_spanning_tree(dist).tocoo()
    labels = corr.index.to_list()

    edges = pd.DataFrame({'stock_a': [labels[i] for i in mst.row],
                          'stock_b': [labels[j] for j in mst.col],
                          'distance': mst.data})

    return edges


def get_stock_feature_df(close, volume, vol_window=20):

    '''
    Builds a long dataframe in the same format as the vertex dataframes used for MIND,
    where each stock is a 'region' and each trading day is a 'vertex' with multiple features

    Features:
        - log_return: daily log return
        - log_volatility: log of rolling volatility over vol_window days
        - log_volume_ratio: log of volume relative to its rolling median (trading activity)
    '''

    returns = np.log(close / close.shift(1))
    volatility = np.log(returns.rolling(vol_window).std())
    volume_ratio = np.log(volume / volume.rolling(vol_window).median())

    feature_df = []

    for ticker in close.columns:
        stock_df = pd.DataFrame({'log_return': returns[ticker],
                                 'log_volatility': volatility[ticker],
                                 'log_volume_ratio': volume_ratio[ticker]})
        stock_df['Label'] = ticker
        feature_df.append(stock_df)

    feature_df = pd.concat(feature_df)
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan).dropna()

    return feature_df


def zscore_features(feature_df, feature_cols):

    # z-score each feature across all stocks, as in the standard MIND pipeline
    feature_df = feature_df.copy()
    feature_df[feature_cols] = (feature_df[feature_cols] - feature_df[feature_cols].mean()) / feature_df[feature_cols].std()

    return feature_df


def pca_features(feature_df, feature_cols, whiten=True):

    '''
    Replaces the features with all of their principal components (fitted across all stocks)

    Parameters:
        - whiten: if True, z-score the principal components (whitening). If False, only rotate,
          which should leave the k-NN KL estimates unchanged because distances are preserved
    '''

    feature_df = zscore_features(feature_df, feature_cols)

    pca = PCA(n_components=len(feature_cols), whiten=whiten)
    components = pca.fit_transform(feature_df[feature_cols])

    feature_df[feature_cols] = components

    return feature_df


def sector_order(sectors):

    # list of tickers sorted by sector, for plotting
    return sorted(sectors.keys(), key=lambda ticker: (sectors[ticker], ticker))


def within_between_sector(matrix, sectors):

    '''
    Mean edge weight within sectors and between sectors

    Parameters:
        - matrix: dataframe (stocks x stocks), e.g. a correlation or MIND matrix
        - sectors: dictionary mapping ticker to sector
    '''

    within, between = [], []
    tickers = matrix.index.to_list()

    for i, a in enumerate(tickers):
        for b in tickers[i + 1:]:
            if sectors[a] == sectors[b]:
                within.append(matrix.at[a, b])
            else:
                between.append(matrix.at[a, b])

    return np.mean(within), np.mean(between)
