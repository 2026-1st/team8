import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ── 경로 설정
PROCESSED_DIR = Path(__file__).parent / "processed"

# ── 데이터 로드
df = pd.read_csv(PROCESSED_DIR / "features_book.csv")

# ── lag 피처 (모델 A용)
LAG_FEATURES = [
    "loan_lag1", "loan_lag2", "loan_lag3",
    "loan_lag4", "loan_lag5", "loan_lag6",
    "loan_ma_3", "loan_ma_6", "loan_growth_1m"
]

# ── 전체 피처 (모델 B용) — target/split/isbn13 제외
ALL_FEATURES = [c for c in df.columns
                if c not in ["isbn13", "target_yyyymm", "split",
                             "target", "aux_target_log1p"]]

# ── train/val/test 분리
train = df[df["split"] == "train"]
val   = df[df["split"] == "val"]
test  = df[df["split"] == "test"]

def evaluate(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"[{name}] MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")

# ── 모델 A: lag 피처만
X_train_A = train[LAG_FEATURES]
X_val_A   = val[LAG_FEATURES]
y_train   = train["target"]
y_val     = val["target"]

# Linear Regression
lr = LinearRegression()
lr.fit(X_train_A, y_train)
evaluate("모델A - LinearRegression", y_val, lr.predict(X_val_A))

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_A, y_train)
evaluate("모델A - RandomForest    ", y_val, rf.predict(X_val_A))

# XGBoost
xgb = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
xgb.fit(X_train_A, y_train)
evaluate("모델A - XGBoost         ", y_val, xgb.predict(X_val_A))

print()

# ── 모델 B: 전체 피처
X_train_B = train[ALL_FEATURES]
X_val_B   = val[ALL_FEATURES]

lr_b = LinearRegression()
lr_b.fit(X_train_B, y_train)
evaluate("모델B - LinearRegression", y_val, lr_b.predict(X_val_B))

rf_b = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_b.fit(X_train_B, y_train)
evaluate("모델B - RandomForest    ", y_val, rf_b.predict(X_val_B))

xgb_b = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
xgb_b.fit(X_train_B, y_train)
evaluate("모델B - XGBoost         ", y_val, xgb_b.predict(X_val_B))