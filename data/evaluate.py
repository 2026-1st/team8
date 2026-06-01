import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ── 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ── 경로 설정
PROCESSED_DIR = Path(__file__).parent / "processed"
OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── 데이터 로드
df = pd.read_csv(PROCESSED_DIR / "features_book.csv")

# ── 전체 피처
ALL_FEATURES = [c for c in df.columns
                if c not in ["isbn13", "target_yyyymm", "split",
                             "target", "aux_target_log1p"]]

# ── train/val/test 분리
train = df[df["split"] == "train"]
val   = df[df["split"] == "val"]
test  = df[df["split"] == "test"]

X_train = train[ALL_FEATURES]
y_train = train["target"]
X_test  = test[ALL_FEATURES]
y_test  = test["target"]

def evaluate(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"[{name}] MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return mae, rmse, r2

# ── 최적 모델로 test 셋 최종 평가
print("=== 최종 Test 셋 평가 ===")

# Random Forest (모델B 최고 성능)
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_mae, rf_rmse, rf_r2 = evaluate("RandomForest (최종)", y_test, rf_pred)

# XGBoost 최적 파라미터
xgb = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                   subsample=0.8, random_state=42, n_jobs=-1)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_mae, xgb_rmse, xgb_r2 = evaluate("XGBoost 튜닝 (최종)", y_test, xgb_pred)

# ── 1. Feature Importance 그래프
print("\n시각화 생성 중...")
feat_imp = pd.Series(xgb.feature_importances_, index=ALL_FEATURES)
top20 = feat_imp.nlargest(20)

plt.figure(figsize=(10, 8))
top20.sort_values().plot(kind='barh', color='steelblue')
plt.title('XGBoost Feature Importance Top 20')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
plt.close()
print("✅ feature_importance.png 저장됨")

# ── 2. 실제값 vs 예측값 scatter plot
plt.figure(figsize=(8, 8))
plt.scatter(y_test, xgb_pred, alpha=0.3, s=5, color='steelblue')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel('실제값')
plt.ylabel('예측값')
plt.title('실제값 vs 예측값 (XGBoost 튜닝)')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "scatter_plot.png", dpi=150)
plt.close()
print("✅ scatter_plot.png 저장됨")

# ── 3. 모델 비교 바 그래프
models = ['RF\n(최종)', 'XGBoost\n(튜닝)']
maes  = [rf_mae, xgb_mae]
rmses = [rf_rmse, xgb_rmse]
r2s   = [rf_r2, xgb_r2]

fig, axes = plt.subplots(1, 3, figsize=(12, 5))
axes[0].bar(models, maes, color=['steelblue', 'orange'])
axes[0].set_title('MAE (낮을수록 좋음)')
axes[1].bar(models, rmses, color=['steelblue', 'orange'])
axes[1].set_title('RMSE (낮을수록 좋음)')
axes[2].bar(models, r2s, color=['steelblue', 'orange'])
axes[2].set_title('R² (높을수록 좋음)')
axes[2].set_ylim(0.9, 1.0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
plt.close()
print("✅ model_comparison.png 저장됨")

print("\n🎉 최종 평가 완료!")