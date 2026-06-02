# -*- coding: utf-8 -*-
"""
모델 결과 점검용 실험 스크립트.

- 지난달 대출량 기반 나이브 baseline
- 누수 후보 피처 제거 실험
- train/val/test 성능 차이
- early stopping, LightGBM 비교
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
CSV  = ROOT / "data" / "processed" / "features_book.csv"
OUT  = ROOT / "review_output"
OUT.mkdir(exist_ok=True)
TUNE_RESULT_PATH = ROOT / "output" / "tune_results.json"

DROP = ["isbn13", "target_yyyymm", "split", "target", "aux_target_log1p"]
LEAK = ["ranking_trend", "ranking_mean", "loanCnt_total"]   # 시간분할 가로지르는 정적 누수 후보
LAG  = ["loan_lag1", "loan_lag2", "loan_lag3", "loan_lag4", "loan_lag5", "loan_lag6",
        "loan_ma_3", "loan_ma_6", "loan_growth_1m"]
def load_xgb_params():
    default_params = dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8)
    if not TUNE_RESULT_PATH.exists():
        return default_params
    with open(TUNE_RESULT_PATH, encoding="utf-8") as f:
        result = json.load(f)
    return result.get("best_params") or default_params


XGB_BEST = load_xgb_params()

results = {}


def reg_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def loan_scale_mae(y_log_true, y_log_pred):
    """log1p 스케일 예측을 실제 대출 '건'으로 역변환한 MAE."""
    return float(mean_absolute_error(np.expm1(y_log_true), np.expm1(y_log_pred)))


def main():
    df = pd.read_csv(CSV)
    feats_all = [c for c in df.columns if c not in DROP]
    feats_noleak = [c for c in feats_all if c not in LEAK]

    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]

    print(f"shape={df.shape}  features_all={len(feats_all)}  features_noleak={len(feats_noleak)}")
    print(f"split: train={len(tr)} val={len(va)} test={len(te)}")
    print(f"DemandScore target: mean={df['target'].mean():.4f} std={df['target'].std():.4f} max={df['target'].max():.4f}")
    print(f"aux_target_log1p: mean={df['aux_target_log1p'].mean():.4f} (test 평균 대출 약 {np.expm1(te['aux_target_log1p']).mean():.0f}건)")
    print("=" * 70)

    AUX = "aux_target_log1p"
    DEM = "target"

    # EXP-1. 나이브 baseline (AUX = log1p 다음달 대출)
    print("\n[EXP-1] 나이브 baseline (타깃 = log1p 다음달 대출)")
    y_te_aux = te[AUX].values
    persist_pred = np.log1p(te["loan_lag1"].values)
    m_persist = reg_metrics(y_te_aux, persist_pred)
    m_persist["MAE_loan_건"] = loan_scale_mae(y_te_aux, persist_pred)

    dummy = DummyRegressor(strategy="mean").fit(tr[feats_all], tr[AUX])
    m_dummy = reg_metrics(y_te_aux, dummy.predict(te[feats_all]))
    results["EXP1_persistence(loan_lag1)"] = m_persist
    results["EXP1_dummy_mean"] = m_dummy
    print(f"  persistence(지난달=다음달): R²={m_persist['R2']:.4f}  MAE_건={m_persist['MAE_loan_건']:.1f}")
    print(f"  dummy(train평균)          : R²={m_dummy['R2']:.4f}")

    # EXP-2. DemandScore 타깃 재현
    print("\n[EXP-2] DemandScore 모델 재현 (전체피처)")
    y_te_dem = te[DEM].values
    rf_dem = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(tr[feats_all], tr[DEM])
    xgb_dem = XGBRegressor(**XGB_BEST, random_state=42, n_jobs=-1).fit(tr[feats_all], tr[DEM])
    results["EXP2_RF_demand"] = reg_metrics(y_te_dem, rf_dem.predict(te[feats_all]))
    results["EXP2_XGBtuned_demand"] = reg_metrics(y_te_dem, xgb_dem.predict(te[feats_all]))
    print(f"  RF        : {results['EXP2_RF_demand']}")
    print(f"  XGB(tuned): {results['EXP2_XGBtuned_demand']}")

    # EXP-3. 실제 대출량 기준 모델 비교
    print("\n[EXP-3] 모델 vs 나이브 (타깃 = log1p 다음달 대출, 전체피처)")
    for name, model in [
        ("LinearRegression", LinearRegression()),
        ("RandomForest", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ("XGB(tuned)", XGBRegressor(**XGB_BEST, random_state=42, n_jobs=-1)),
    ]:
        model.fit(tr[feats_all], tr[AUX])
        pred = model.predict(te[feats_all])
        m = reg_metrics(y_te_aux, pred)
        m["MAE_loan_건"] = loan_scale_mae(y_te_aux, pred)
        results[f"EXP3_{name}_aux"] = m
        gain = m_persist["MAE_loan_건"] - m["MAE_loan_건"]
        print(f"  {name:16s}: R²={m['R2']:.4f}  MAE_건={m['MAE_loan_건']:.1f}  (나이브 대비 {gain:+.1f}건)")

    # EXP-4. 누수 후보 피처 제거
    print("\n[EXP-4] 누수 피처 ablation (타깃=AUX, XGB tuned)")
    xgb_all = XGBRegressor(**XGB_BEST, random_state=42, n_jobs=-1).fit(tr[feats_all], tr[AUX])
    xgb_nol = XGBRegressor(**XGB_BEST, random_state=42, n_jobs=-1).fit(tr[feats_noleak], tr[AUX])
    m_all = reg_metrics(y_te_aux, xgb_all.predict(te[feats_all]));  m_all["MAE_loan_건"] = loan_scale_mae(y_te_aux, xgb_all.predict(te[feats_all]))
    m_nol = reg_metrics(y_te_aux, xgb_nol.predict(te[feats_noleak])); m_nol["MAE_loan_건"] = loan_scale_mae(y_te_aux, xgb_nol.predict(te[feats_noleak]))
    results["EXP4_XGB_with_leak"] = m_all
    results["EXP4_XGB_no_leak"] = m_nol
    print(f"  누수 포함 : R²={m_all['R2']:.4f}  MAE_건={m_all['MAE_loan_건']:.1f}")
    print(f"  누수 제거 : R²={m_nol['R2']:.4f}  MAE_건={m_nol['MAE_loan_건']:.1f}  (ΔR²={m_nol['R2']-m_all['R2']:+.4f})")

    # EXP-5. Overfitting: train/val/test gap (AUX, XGB tuned)
    print("\n[EXP-5] Overfitting 점검 (train/val/test R²)")
    xgb_of = XGBRegressor(**XGB_BEST, random_state=42, n_jobs=-1).fit(tr[feats_all], tr[AUX])
    r2_tr = r2_score(tr[AUX], xgb_of.predict(tr[feats_all]))
    r2_va = r2_score(va[AUX], xgb_of.predict(va[feats_all]))
    r2_te = r2_score(te[AUX], xgb_of.predict(te[feats_all]))
    results["EXP5_overfit_gap"] = {"train_R2": float(r2_tr), "val_R2": float(r2_va), "test_R2": float(r2_te),
                                   "train_minus_test": float(r2_tr - r2_te)}
    print(f"  train R²={r2_tr:.4f}  val R²={r2_va:.4f}  test R²={r2_te:.4f}  (train-test gap={r2_tr-r2_te:+.4f})")

    # EXP-6. 고도화: XGB early stopping + LightGBM (AUX)
    print("\n[EXP-6] 고도화 (타깃=AUX)")
    # 6a. XGB early stopping (val 기준)
    try:
        try:
            xgb_es = XGBRegressor(n_estimators=2000, max_depth=4, learning_rate=0.05, subsample=0.8,
                                  random_state=42, n_jobs=-1, early_stopping_rounds=50, eval_metric="rmse")
            xgb_es.fit(tr[feats_all], tr[AUX], eval_set=[(va[feats_all], va[AUX])], verbose=False)
        except TypeError:
            xgb_es = XGBRegressor(n_estimators=2000, max_depth=4, learning_rate=0.05, subsample=0.8,
                                  random_state=42, n_jobs=-1)
            xgb_es.fit(tr[feats_all], tr[AUX], eval_set=[(va[feats_all], va[AUX])],
                       early_stopping_rounds=50, verbose=False)
        best_it = getattr(xgb_es, "best_iteration", None)
        pred = xgb_es.predict(te[feats_all])
        m = reg_metrics(y_te_aux, pred); m["MAE_loan_건"] = loan_scale_mae(y_te_aux, pred); m["best_iteration"] = best_it
        results["EXP6_XGB_earlystop"] = m
        print(f"  XGB early-stop : R²={m['R2']:.4f}  MAE_건={m['MAE_loan_건']:.1f}  (트리 {best_it}개에서 멈춤 / 고정200 대비)")
    except Exception as e:
        print(f"  XGB early-stop 실패: {e}")

    # 6b. LightGBM
    try:
        from lightgbm import LGBMRegressor
        lgb = LGBMRegressor(n_estimators=400, learning_rate=0.05, max_depth=-1, random_state=42, n_jobs=-1, verbose=-1)
        lgb.fit(tr[feats_all], tr[AUX])
        pred = lgb.predict(te[feats_all])
        m = reg_metrics(y_te_aux, pred); m["MAE_loan_건"] = loan_scale_mae(y_te_aux, pred)
        results["EXP6_LightGBM"] = m
        print(f"  LightGBM       : R²={m['R2']:.4f}  MAE_건={m['MAE_loan_건']:.1f}")
    except Exception as e:
        print(f"  LightGBM 실패: {e}")

    # EXP-7. EDA 그림 버그 수정본
    print("\n[EXP-7] EDA target_distribution 수정본 생성")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].hist(df[DEM], bins=50, color="#888", edgecolor="white")
    axes[0].set_title("(A) 'target' = DemandScore 0~1 (팀 학습 타깃)\nstd=%.3f, 대부분 0 근처" % df[DEM].std())
    axes[1].hist(df[AUX], bins=50, color="steelblue", edgecolor="white")
    axes[1].set_title("(B) aux_target_log1p (log1p 다음달 대출) [올바른 EDA]")
    axes[2].hist(np.expm1(df[AUX]), bins=50, color="orange", edgecolor="white")
    axes[2].set_title("(C) 실제 대출 건수 = expm1(aux)\n(target이 아니라 aux 기준)")
    for ax in axes:
        ax.set_ylabel("빈도")
    try:
        plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass
    plt.tight_layout()
    plt.savefig(OUT / "EDA_target_distribution_FIXED.png", dpi=140)
    plt.close()

    # baseline vs model 건-MAE 막대
    labels = ["나이브\n(지난달)", "Linear", "RandomForest", "XGB(tuned)", "XGB(no-leak)"]
    vals = [
        results["EXP1_persistence(loan_lag1)"]["MAE_loan_건"],
        results["EXP3_LinearRegression_aux"]["MAE_loan_건"],
        results["EXP3_RandomForest_aux"]["MAE_loan_건"],
        results["EXP3_XGB(tuned)_aux"]["MAE_loan_건"],
        results["EXP4_XGB_no_leak"]["MAE_loan_건"],
    ]
    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, vals, color=["gray", "#AED6F1", "#5DADE2", "#2E75B6", "#E74C3C"])
    plt.ylabel("Test MAE (실제 대출 건수)")
    plt.title("나이브 vs 모델 실제 건 단위 오차 (낮을수록 좋음)")
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(OUT / "baseline_vs_model_MAE.png", dpi=140)
    plt.close()
    print(f"  저장: {OUT}\\EDA_target_distribution_FIXED.png, baseline_vs_model_MAE.png")

    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n결과 저장: {OUT}\\results.json")
    print("=" * 70)
    print("완료.")


if __name__ == "__main__":
    main()
