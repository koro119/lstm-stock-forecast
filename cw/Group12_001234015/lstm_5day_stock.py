"""
LSTM stock price prediction – 5 day forecast for AAPL.

This script is based on public LSTM stock prediction examples
(for example Fadheli 2025 on ThePythonCode and a Kaggle notebook
by Faress Ayah), but I adapted it for this coursework:
- uses yfinance to download AAPL data
- uses a 60 day lookback window
- predicts the next 5 closing prices at once
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import yfinance as yf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# basic config
TICKER = "AAPL"
START_DATE = "2010-01-01"
END_DATE = "2024-12-31"

LOOKBACK = 60      # past days
HORIZON = 5        # future days
TEST_RATIO = 0.2   # test split

np.random.seed(42)


def load_data(ticker, start, end):
    """Download daily stock prices and keep only the Close column."""
    df = yf.download(ticker, start=start, end=end)
    df = df[["Close"]].copy()
    df.dropna(inplace=True)
    return df


def scale_data(close_df):
    """Scale close prices to [0, 1] with MinMaxScaler."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_values = scaler.fit_transform(close_df.values)
    return scaled_values, scaler


def create_sequences(scaled_values, lookback, horizon):
    """
    Build sliding windows:
    X: previous `lookback` days
    y: next `horizon` days
    """
    X, y = [], []
    for i in range(lookback, len(scaled_values) - horizon + 1):
        past = scaled_values[i - lookback:i, 0]
        future = scaled_values[i:i + horizon, 0]
        X.append(past)
        y.append(future)

    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y


def train_test_split_time_series(X, y, test_ratio):
    """Split X and y into train and test sets, keeping time order."""
    n_samples = X.shape[0]
    n_test = int(n_samples * test_ratio)
    n_train = n_samples - n_test

    X_train = X[:n_train]
    y_train = y[:n_train]
    X_test = X[n_train:]
    y_test = y[n_train:]
    return X_train, X_test, y_train, y_test


def build_lstm_model(lookback, horizon):
    """Simple LSTM model for multi-step regression."""
    model = Sequential()
    model.add(LSTM(64, input_shape=(lookback, 1)))
    model.add(Dropout(0.2))
    model.add(Dense(horizon))
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_model(model, X_train, y_train, epochs=30, batch_size=32):
    """Train the model with a small validation split."""
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=1,
    )
    return history


def inverse_transform_sequences(data_2d, scaler, horizon):
    """Inverse transform batched horizon predictions using the scaler."""
    flat = data_2d.reshape(-1, 1)
    inv_flat = scaler.inverse_transform(flat)
    return inv_flat.reshape(-1, horizon)


def evaluate_and_plot(model, X_test, y_test, scaler, horizon, ticker):
    """Evaluate MAE / RMSE and plot the first day of each forecast."""
    y_pred_scaled = model.predict(X_test)

    y_test_inv = inverse_transform_sequences(y_test, scaler, horizon)
    y_pred_inv = inverse_transform_sequences(y_pred_scaled, scaler, horizon)

    y_test_flat = y_test_inv.flatten()
    y_pred_flat = y_pred_inv.flatten()

    mae = mean_absolute_error(y_test_flat, y_pred_flat)
    mse = mean_squared_error(y_test_flat, y_pred_flat)
    rmse = np.sqrt(mse)

    print(f"\n=== Test Metrics for {ticker} ({horizon}-day horizon) ===")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")

    # plot only day 1 of each forecast window
    n_show = min(50, len(y_test_inv))
    plt.figure(figsize=(10, 5))
    plt.plot(y_test_inv[:n_show, 0], label="Actual (day 1)")
    plt.plot(y_pred_inv[:n_show, 0], label="Predicted (day 1)", linestyle="--")
    plt.title(f"{ticker} – actual vs predicted (day 1 of {horizon}-day forecast)")
    plt.xlabel("Test sample index")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return mae, rmse, y_test_inv, y_pred_inv


def predict_next_5_days(model, scaled_values, scaler, lookback, horizon):
    """Use the last `lookback` days to predict the next 5 days."""
    last_window = scaled_values[-lookback:].reshape(1, lookback, 1)
    next_scaled = model.predict(last_window)
    next_inv = inverse_transform_sequences(next_scaled, scaler, horizon)
    return next_inv[0]


def main():
    print(f"Downloading data for {TICKER}...")
    df = load_data(TICKER, START_DATE, END_DATE)
    print(df.head())

    scaled_values, scaler = scale_data(df)

    X, y = create_sequences(scaled_values, LOOKBACK, HORIZON)
    print(f"Total samples: {X.shape[0]}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split_time_series(
        X, y, TEST_RATIO
    )
    print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    model = build_lstm_model(LOOKBACK, HORIZON)
    model.summary()

    _ = train_model(model, X_train, y_train, epochs=30, batch_size=32)

    mae, rmse, y_test_inv, y_pred_inv = evaluate_and_plot(
        model, X_test, y_test, scaler, HORIZON, TICKER
    )

    next_5 = predict_next_5_days(model, scaled_values, scaler, LOOKBACK, HORIZON)
    print(f"\nPredicted next {HORIZON} days for {TICKER} (demo, not financial advice):")
    for i, price in enumerate(next_5, start=1):
        print(f"Day +{i}: {price:.2f}")


if __name__ == "__main__":
    main()
