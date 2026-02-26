Topological Data Analysis (TDA) for Market Regime Detection

This repository contains an easy example of the application of Algebraic Topology to financial time series to predict market crashes.

1. The Mathematical Framework
Financial markets are highly complex dynamical systems. Instead of relying on standard rolling statistics or classical technical indicators, this project uses Persistent Homology to capture the underlying shape of the market data before severe drawdowns.

We reconstruct the phase space of the S&P 500 index. By mapping the time series of daily log-returns into a point cloud in $\mathbb{R}^d$ (using a time delay $\tau$), we can analyse the structural dynamics of the market.

We compute the persistent homology of this point cloud over a rolling window. By analysing the persistence of connected components ($H_0$) and 1-dimensional holes ($H_1$), we extract topological features that quantify when the market's structural complexity begins to collapse (often a precursor to highly correlated market crashes).

2. The Machine Learning Model
The extracted topological features are fed into a baseline Random Forest Classifier (`scikit-learn`) to predict whether the market will face a severe drawdown within the next 5 trading days. 

This demonstrates how pure mathematical research and TDA can be operationalised as an alpha-generating signal or a risk-management overlay in algorithmic trading.

To run the pipeline locally, install the required packages:
```bash
pip install yfinance numpy pandas ripser scikit-learn