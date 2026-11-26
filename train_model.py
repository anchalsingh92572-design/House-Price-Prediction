from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "house_prices.csv").drop_duplicates()
X, y = df.drop(columns="SalePrice_INR"), df["SalePrice_INR"]
numeric = X.select_dtypes(include=np.number).columns.tolist()
categorical = X.select_dtypes(exclude=np.number).columns.tolist()
preprocessor = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
    ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical)
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=180, learning_rate=0.05, max_depth=2, loss="huber", random_state=42),
    "Extra Trees": ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1)
}
rows, fitted = [], {}
for name, estimator in models.items():
    pipeline = Pipeline([("preprocessing", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    prediction = pipeline.predict(X_test)
    rows.append({
        "Model": name,
        "MAE_INR": mean_absolute_error(y_test, prediction),
        "RMSE_INR": np.sqrt(mean_squared_error(y_test, prediction)),
        "R2": r2_score(y_test, prediction)
    })
    fitted[name] = pipeline
results = pd.DataFrame(rows).sort_values("RMSE_INR")
(results).to_csv(ROOT / "outputs" / "model_comparison.csv", index=False)
best_name = results.iloc[0]["Model"]
best_model = fitted[best_name]
joblib.dump(best_model, ROOT / "models" / "best_house_price_model.joblib")
prediction = best_model.predict(X_test)
pd.DataFrame({
    "Actual_Price_INR": y_test.to_numpy(),
    "Predicted_Price_INR": prediction
}).to_csv(ROOT / "outputs" / "test_predictions.csv", index=False)
print(results.to_string(index=False))
print("\nSelected model:", best_name)
