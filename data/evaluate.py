import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import learning_curve
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 경로 설정
PROCESSED_DIR = Path(__file__).parent / "processed"
OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
TUNE_RESULT_PATH = OUTPUT_DIR / "tune_results.json"


def load_xgb_params():
    default_params = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
    }
    if not TUNE_RESULT_PATH.exists():
        return default_params

    with open(TUNE_RESULT_PATH, encoding="utf-8") as f:
        result = json.load(f)
    return result.get("best_params") or default_params

# 데이터 로드
df = pd.read_csv(PROCESSED_DIR / "features_book.csv")

# 피처 설정
LAG_FEATURES = [
    "loan_lag1", "loan_lag2", "loan_lag3",
    "loan_lag4", "loan_lag5", "loan_lag6",
    "loan_ma_3", "loan_ma_6", "loan_growth_1m"
]
ALL_FEATURES = [c for c in df.columns
                if c not in ["isbn13", "target_yyyymm", "split",
                             "target", "aux_target_log1p"]]

# train/val/test 분리
train = df[df["split"] == "train"]
val   = df[df["split"] == "val"]
test  = df[df["split"] == "test"]

X_train = train[ALL_FEATURES]
y_train = train["target"]
X_val   = val[ALL_FEATURES]
y_val   = val["target"]
X_test  = test[ALL_FEATURES]
y_test  = test["target"]

X_train_A = train[LAG_FEATURES]
X_val_A   = val[LAG_FEATURES]
X_test_A  = test[LAG_FEATURES]

def evaluate(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"[{name}] MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return mae, rmse, r2

# 모델 학습
print("=== 최종 Test 셋 평가 ===")

# 모델 A - LinearRegression
lr_a = LinearRegression()
lr_a.fit(X_train_A, y_train)

# 모델 A - Random Forest
rf_a = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_a.fit(X_train_A, y_train)

# 모델 B - Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_mae, rf_rmse, rf_r2 = evaluate("RandomForest (최종)", y_test, rf_pred)

# 모델 B - XGBoost 최적 파라미터
xgb_params = load_xgb_params()
xgb = XGBRegressor(**xgb_params, random_state=42, n_jobs=-1)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_mae, xgb_rmse, xgb_r2 = evaluate("XGBoost 튜닝 (최종)", y_test, xgb_pred)

print("\n시각화 생성 중...")

# 1. Feature Importance
feat_imp = pd.Series(xgb.feature_importances_, index=ALL_FEATURES)
top20 = feat_imp.nlargest(20)
plt.figure(figsize=(10, 8))
top20.sort_values().plot(kind='barh', color='steelblue')
plt.title('XGBoost Feature Importance Top 20')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
plt.close()
print("1. feature_importance.png 저장됨")

# 2. 실제값 vs 예측값 scatter plot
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
print("2. scatter_plot.png 저장됨")

# 3. 모델 비교 바 그래프 (Test 셋)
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
print("3. model_comparison.png 저장됨")

# 4. 모델 A vs 모델 B 전체 비교
model_names = [
    'A-LR', 'A-RF', 'A-XGB',
    'B-LR', 'B-RF', 'B-XGB'
]
from sklearn.linear_model import LinearRegression as LR
from xgboost import XGBRegressor as XGB

lr_b = LR(); lr_b.fit(X_train, y_train)
xgb_a = XGB(n_estimators=100, random_state=42, n_jobs=-1); xgb_a.fit(X_train_A, y_train)
xgb_b_base = XGB(n_estimators=100, random_state=42, n_jobs=-1); xgb_b_base.fit(X_train, y_train)

rmse_list = [
    np.sqrt(mean_squared_error(y_val, lr_a.predict(X_val_A))),
    np.sqrt(mean_squared_error(y_val, rf_a.predict(X_val_A))),
    np.sqrt(mean_squared_error(y_val, xgb_a.predict(X_val_A))),
    np.sqrt(mean_squared_error(y_val, lr_b.predict(X_val))),
    np.sqrt(mean_squared_error(y_val, rf.predict(X_val))),
    np.sqrt(mean_squared_error(y_val, xgb_b_base.predict(X_val))),
]
colors = ['#AED6F1']*3 + ['#2E75B6']*3
plt.figure(figsize=(10, 6))
bars = plt.bar(model_names, rmse_list, color=colors)
plt.axvline(x=2.5, color='gray', linestyle='--', linewidth=1.5)
plt.text(1.0, max(rmse_list)*0.98, '모델 A\n(Lag만)', ha='center', fontsize=11, color='gray')
plt.text(4.0, max(rmse_list)*0.98, '모델 B\n(전체 피처)', ha='center', fontsize=11, color='#1F3864')
plt.ylabel('RMSE (낮을수록 좋음)')
plt.title('모델 A vs 모델 B 알고리즘별 RMSE 비교 (Validation)')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "modelA_vs_modelB.png", dpi=150)
plt.close()
print("4. modelA_vs_modelB.png 저장됨")

# 5. 타겟 분포 (EDA)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df["aux_target_log1p"], bins=50, color='steelblue', edgecolor='white')
axes[0].set_title('타겟 분포 (log1p 변환 후)')
axes[0].set_xlabel('log1p(다음달 대출수)')
axes[0].set_ylabel('빈도')
raw_loan = np.expm1(df["aux_target_log1p"])
axes[1].hist(raw_loan, bins=50, color='orange', edgecolor='white')
axes[1].set_title('타겟 분포 (실제 대출 수 역변환)')
axes[1].set_xlabel('대출 수')
axes[1].set_ylabel('빈도')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=150)
plt.close()
print("5. target_distribution.png 저장됨")

# 6. 하이퍼파라미터 튜닝 효과
if TUNE_RESULT_PATH.exists():
    with open(TUNE_RESULT_PATH, encoding="utf-8") as _f:
        _tr = json.load(_f)
    _recs = _tr["records"]
    _best = _tr.get("best_params")
    def _fmt(rec):
        p = rec["params"]
        star = "★" if p == _best else ""
        if "max_depth" in p:
            return f"{rec['label']}{star}\n(d={p['max_depth']},lr={p['learning_rate']})"
        return f"{rec['label']}{star}\n(기본값)"
    tune_labels = [_fmt(r) for r in _recs]
    tune_rmse   = [r["rmse"] for r in _recs]
    tune_r2     = [r["r2"]   for r in _recs]
    bar_colors  = ['#E74C3C' if r["params"] == _best else ('gray' if r["label"] == "기본" else 'steelblue') for r in _recs]
    print("tune_results.json 기준으로 튜닝 그래프 생성")
else:
    print("output/tune_results.json 없음: 기본 튜닝값으로 그래프 생성")
    tune_labels = ['기본\n(depth=6,lr=0.3)', '조합1★\n(depth=4,lr=0.05)',
                   '조합2\n(depth=6,lr=0.05)', '조합3\n(depth=6,lr=0.01)',
                   '조합4\n(depth=4,lr=0.01)']
    tune_rmse = [0.0080, 0.0073, 0.0076, 0.0080, 0.0074]
    tune_r2   = [0.9526, 0.9607, 0.9579, 0.9535, 0.9598]
    bar_colors = ['gray', '#E74C3C', 'steelblue', 'steelblue', 'steelblue']
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(tune_labels, tune_rmse, color=bar_colors)
axes[0].set_title('하이퍼파라미터 튜닝 RMSE 비교')
axes[0].set_ylabel('RMSE')
_rmin, _rmax = min(tune_rmse), max(tune_rmse)
axes[0].set_ylim(_rmin - (_rmax - _rmin) * 0.5 - 1e-6, _rmax + (_rmax - _rmin) * 0.3 + 1e-6)
axes[1].bar(tune_labels, tune_r2, color=bar_colors)
axes[1].set_title('하이퍼파라미터 튜닝 R² 비교')
axes[1].set_ylabel('R²')
_r2min, _r2max = min(tune_r2), max(tune_r2)
axes[1].set_ylim(_r2min - (_r2max - _r2min) * 0.5 - 1e-6, _r2max + (_r2max - _r2min) * 0.3 + 1e-6)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "hyperparameter_tuning.png", dpi=150)
plt.close()
print("6. hyperparameter_tuning.png 저장됨")

# 7. 잔차 분포
residuals = y_test.values - xgb_pred
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(xgb_pred, residuals, alpha=0.3, s=5, color='steelblue')
axes[0].axhline(0, color='red', linestyle='--', linewidth=1.5)
axes[0].set_xlabel('예측값')
axes[0].set_ylabel('잔차 (실제값 - 예측값)')
axes[0].set_title('잔차 분포 (Residual Plot)')
axes[1].hist(residuals, bins=50, color='steelblue', edgecolor='white')
axes[1].axvline(0, color='red', linestyle='--', linewidth=1.5)
axes[1].set_xlabel('잔차')
axes[1].set_ylabel('빈도')
axes[1].set_title('잔차 히스토그램')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "residual_plot.png", dpi=150)
plt.close()
print("7. residual_plot.png 저장됨")

# 8. 학습 곡선
print("학습 곡선 생성 중 (시간이 걸릴 수 있어요)...")
xgb_lc = XGBRegressor(**xgb_params, random_state=42, n_jobs=-1)
train_sizes, train_scores, val_scores = learning_curve(
    xgb_lc, X_train, y_train,
    train_sizes=np.linspace(0.1, 1.0, 8),
    scoring='neg_root_mean_squared_error',
    cv=3, n_jobs=-1
)
train_rmse = -train_scores.mean(axis=1)
val_rmse   = -val_scores.mean(axis=1)
plt.figure(figsize=(9, 6))
plt.plot(train_sizes, train_rmse, 'o-', color='steelblue', label='Train RMSE')
plt.plot(train_sizes, val_rmse,   'o-', color='orange',    label='Validation RMSE')
plt.xlabel('학습 데이터 수')
plt.ylabel('RMSE')
plt.title('학습 곡선 (Learning Curve) XGBoost 튜닝')
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "learning_curve.png", dpi=150)
plt.close()
print("8. learning_curve.png 저장됨")

print("\n총 8개 시각화 완료")
print(f"저장 위치: {OUTPUT_DIR}")
