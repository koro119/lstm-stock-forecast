LSTM Stock Prediction Project
Dataset Information

This project uses Apple (AAPL) historical stock price data, sourced automatically through the Yahoo Finance API (yfinance).
The dataset includes daily closing prices over a multi-year period and is downloaded programmatically — the marker does not need to download any files manually.

The model uses this dataset to train an LSTM neural network for time-series forecasting and produces a graph of Actual vs Predicted stock prices, as well as a short-term forecast.

Required Python Libraries (Install Commands)
Windows

Copy and paste:

pip install tensorflow numpy pandas matplotlib scikit-learn yfinance

macOS – Intel
pip install tensorflow numpy pandas matplotlib scikit-learn yfinance

macOS – Apple Silicon (M1/M2/M3)
pip install numpy pandas matplotlib scikit-learn yfinance
pip install tensorflow-macos
pip install tensorflow-metal