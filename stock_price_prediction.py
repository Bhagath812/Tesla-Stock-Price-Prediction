import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

df = pd.read_csv("TESLA_clean.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

df["Return"] = df["Close"].pct_change()
df["HL_Range"] = (df["High"] - df["Low"]) / df["Close"]
df["OC_Change"] = (df["Close"] - df["Open"]) / df["Open"]

for lag in [1, 2, 3, 5, 10]:
    df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)
    df[f"Return_Lag_{lag}"] = df["Return"].shift(lag)

for w in [5, 10, 20]:
    df[f"SMA_{w}"] = df["Close"].rolling(w).mean()
    df[f"Volatility_{w}"] = df["Return"].rolling(w).std()

df["Volume_Change"] = df["Volume"].pct_change()
df["Target_Next_Close"] = df["Close"].shift(-1)

feature_cols = [c for c in df.columns
                if c not in ["Date", "Target_Next_Close", "Close", "Adj Close"]]
data = df.dropna(subset=feature_cols + ["Target_Next_Close"])

X, y = data[feature_cols], data["Target_Next_Close"]
split = int(len(data) * 0.80)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=400, max_depth=10, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.03,
        loss="huber", random_state=42
    )
}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    r2 = r2_score(y_test, pred)
    mape = np.mean(np.abs((y_test - pred) / y_test)) * 100
    print(f"{name}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}, MAPE={mape:.2f}%")

# Train Random Forest on all available labeled observations for next-day estimate.
best = models["Random Forest"]
best.fit(X, y)
next_day = best.predict(df[feature_cols].iloc[[-1]])[0]
print(f"Estimated next-day Tesla closing price: ${next_day:.2f}")
