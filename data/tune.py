import json
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# 경로 설정
PROCESSED_DIR = Path(__file__).parent / "processed"
OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# 데이터 로드
df = pd.read_csv(PROCESSED_DIR / "features_book.csv")

# 전체 피처
ALL_FEATURES = [c for c in df.columns
                if c not in ["isbn13", "target_yyyymm", "split",
                             "target", "aux_target_log1p"]]

# train/val 분리
train = df[df["split"] == "train"]
val   = df[df["split"] == "val"]

X_train = train[ALL_FEATURES]
y_train = train["target"]
X_val   = val[ALL_FEATURES]
y_val   = val["target"]

def evaluate(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"[{name}] MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return float(rmse), float(r2)

tune_records = []

# 기본 XGBoost
xgb = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
xgb.fit(X_train, y_train)
rmse0, r20 = evaluate("XGBoost 기본", y_val, xgb.predict(X_val))
tune_records.append({"label": "기본", "params": {"n_estimators": 100}, "rmse": rmse0, "r2": r20})

# 튜닝 파라미터 조합
params_list = [
    {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8},
    {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8},
    {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.01, "subsample": 0.9},
    {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.01, "subsample": 0.7},
]

best_rmse = 9999
best_params = None

for i, params in enumerate(params_list):
    model = XGBRegressor(**params, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    rmse, r2 = evaluate(f"튜닝 조합{i+1} {params}", y_val, pred)
    tune_records.append({"label": f"조합{i+1}", "params": params, "rmse": rmse, "r2": r2})
    if rmse < best_rmse:
        best_rmse = rmse
        best_params = params

result = {"best_params": best_params, "best_rmse": best_rmse, "records": tune_records}
with open(OUTPUT_DIR / "tune_results.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"\n최적 파라미터: {best_params}")
print(f"최적 RMSE: {best_rmse:.4f}")
print(f"결과 저장: {OUTPUT_DIR / 'tune_results.json'}")
