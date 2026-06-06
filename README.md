# 도서관 빅데이터 기반 미래 대출 수요 예측 프로젝트
본 프로젝트는 도서관정보나루(Library BigData) 공개 API 기반의 도서 대출 데이터를 활용하여 다음 달 도서 대출 수요를 예측하는 머신러닝 프로젝트이다.

단순히 현재 인기 도서를 분석하는 것이 아니라, 과거 대출 이력, 도서 메타데이터, 이용자 인구통계, 급상승 도서, 월별 트렌드 키워드 정보를 결합하여 미래 수요를 예측한다.

핵심 기여는 TF-IDF × TextRank 기반 트렌드 키워드 유사도 피처를 설계하여, 사회적 트렌드와 도서 내용의 관련성을 수치화한 것이다.

## 프로젝트 개요

공공 도서관은 매달 대규모 도서 대출 데이터를 생성하지만, 대부분의 도서관 시스템은 현재 인기 도서나 과거 대출 순위를 보여주는 방식에 머무르는 경우가 많다.

이러한 방식은 다음과 같은 한계를 가진다.

• 미래 트렌드 반영이 어렵다.
• 급상승 도서를 사전에 감지하기 어렵다.
• 방학, 시험기간, 계절성 등 시간 패턴을 충분히 반영하지 못한다.
• 연령대·성별 등 이용자 인구통계 정보를 수요 예측에 활용하기 어렵다.
• 사회적 이슈나 트렌드 키워드가 도서 수요에 미치는 영향을 정량화하기 어렵다.
• 예측 결과를 도서관 운영 의사결정에 직접 연결하기 어렵다.

따라서 본 프로젝트는 다음 질문에 답하는 것을 목표로 한다.

Q1. 도서의 과거 대출 이력, 이용자 인구통계, TF-IDF × TextRank 기반 트렌드 키워드 유사도를 결합하여 다음 달 도서 대출 수요를 예측할 수 있는가?

Q2. 트렌드 피처는 단순 Lag 피처 대비 실질적인 성능 향상을 가져오는가?

---

## 프로젝트 목표

본 프로젝트의 주요 목표는 다음과 같다.

도서관정보나루 API 기반 3개년 데이터 수집
• ISBN별 도서 이용 분석 데이터 재수집 및 유효 ISBN 확대
• 미래 대출 수요 예측을 위한 피처 엔지니어링
• TF-IDF × TextRank 기반 트렌드 NLP 피처 설계
• Lag-only 모델 A와 전체 피처 모델 B 비교 실험
• Linear Regression, Random Forest, XGBoost 모델 비교
• XGBoost 하이퍼파라미터 튜닝
MLP 딥러닝 모델 추가 실험
나이브 Baseline 대비 실질적 예측 개선량 검증
도서관 운영 의사결정 활용 가능성 제시

---

## 문제 정의

본 프로젝트는 회귀 기반 지도학습 문제로 정의한다.

f(Book, Trend, User, Time, Keyword) → 다음 달 도서 대출 수요

문제 유형: 회귀 Regression
입력: X도서 정보, 과거 대출 패턴, 이용자 인구통계, 시간 정보, 키워드 트렌드
출력: y다음 달 도서 대출 수요
샘플 단위: 1행 = 1 ISBN × 1 target_yyyymm
주요 타겟: demand_score
보조 타겟: aux_target_log1p
평가 지표: MAE, RMSE, R²

---

## 데이터 출처 및 수집 범위

본 프로젝트는 도서관정보나루 공개 API 및 CSV 데이터를 활용한다.

데이터 출처: 도서관정보나루 Library BigData
수집 기간: 2023년 1월 ~ 2025년 12월
전체 샘플 수: 104,572행
최종 피처 수: 62개
상세 API 커버리지: 1,030 ISBN / 12,821 ISBN
결측치: NaN 0개

초기 수집 단계에서는 usageAnalysisList API의 유효 ISBN이 66개에 불과했으나, 수집 로직을 개선하고 재수집을 수행하여 유효 ISBN을 1,030개로 확대하였다.

---

## 사용 데이터

| 파일명                        | 설명             | 활용 피처              |
| -------------------------- | -------------- | ------------------ |
| `popular_books_{Y}.csv`    | 월별 인기 대출 도서    | 순위 피처, 도서 메타 피처    |
| `monthly_keywords_{Y}.csv` | 이달의 키워드        | 트렌드 NLP 피처         |
| `hot_trends_{Y}.csv`       | 대출 급상승 도서      | Hot Trend 피처       |
| `usage_books_raw.csv`      | ISBN별 도서 기본 정보 | 도서 메타, 누적 이용 통계    |
| `loan_history_raw.csv`     | ISBN별 월별 대출 이력 | 대출 시계열 Lag 피처      |
| `book_keywords_raw.csv`    | 도서별 키워드        | TextRank 기반 도서 키워드 |
| `loan_groups_raw.csv`      | 연령·성별 이용자 그룹   | 인구통계 피처            |
| `co_loan_books_raw.csv`    | 함께 대출된 도서      | Co-loan 피처         |
| `mania_rec_books_raw.csv`  | 마니아 추천 도서      | 추천 관련 raw 데이터      |
| `reader_rec_books_raw.csv` | 다독자 추천 도서      | 추천 관련 raw 데이터      |

---

## 전체 파이프라인

본 프로젝트의 전체 파이프라인은 다음과 같다.

1. 데이터 수집
   dataset.py
   → 도서관정보나루 API 기반 raw CSV 생성

2. 전처리 및 피처 엔지니어링
   process.py
   → 104,572행 × 62개 피처 생성

3. 모델 학습
   train.py
   → 모델 A vs 모델 B 비교

4. 하이퍼파라미터 튜닝
   tune.py
   → XGBoost 최적 파라미터 탐색

5. 최종 평가
   evaluate.py
   → Test 셋 평가 및 시각화 생성

6. 추가 검증
   review_experiments.py
   → 나이브 Baseline, 누수 검증, 과적합 분석

7. MLP 딥러닝 실험
   기계학습기초_team8_MLP.ipynb
   → TensorFlow + Google Colab 기반 신경망 모델 실험

핵심 설계 원칙은 데이터 누수 방지이다. 모든 피처는 예측 대상 월 이전 시점의 데이터만 사용하며, 인코더와 정규화 통계는 반드시 Train 셋에서만 fit한다.

---

## 피처 엔지니어링

data/process.py는 raw 데이터를 모델 학습용 피처 행렬로 변환한다.

최종 산출물은 다음과 같다.

data/processed/features_book.csv

104,572 rows × 62 features
NaN 없음

---

## 주요 피처 그룹

1. 시계영 Lag 피처

과거 6개월의 대출 건수와 순위 변화를 피처로 사용한다.

| 피처 그룹  | 주요 피처                                                                              |  개수 |
| ------ | ---------------------------------------------------------------------------------- | --: |
| 대출 시계열 | `loan_lag1~6`, `loan_mean`, `loan_max`, `loan_ma_3`, `loan_ma_6`, `loan_growth_1m` | 11개 |
| 순위 시계열 | `rank_lag1~6`, `rank_mean`, `rank_trend`, `rank_std`                               |  9개 |

2. 도서 특성 피처

| 피처 그룹     | 주요 피처                                                                      | 개수 |
| --------- | -------------------------------------------------------------------------- | -: |
| Hot Trend | `hot_trend_recency`, `rank_gain_lag1`, `rank_gain_lag2`, `hot_trend_count` | 5개 |
| 도서 메타     | `bookname_length`, `book_age`, `kdc_class_enc`, `author_freq`              | 6개 |
| 이용 통계     | `loanCnt_total`, `co_loan_count`, `co_loan_avg_pub_year` 등                 | 7개 |
| 인구통계      | `female_ratio`, `main_age_group_enc`, `age_group_count` 등                  | 6개 |
| 시리즈       | `has_vol`, `vol_num`, `series_size` 등                                      | 5개 |
| 시간        | `month_num`, `season_enc`, `is_vacation`, `is_semester_start`              | 4개 |
| 기타 NLP    | `keyword_count`, `keyword_weight_sum` 등                                    | 4개 |

3. 트렌드 NLP 피처

본 프로젝트의 핵심 제안 피처이다.

| 피처명                        | 설명                           |
| -------------------------- | ---------------------------- |
| `keyword_trend_similarity` | 도서 키워드와 전달 트렌드 키워드의 가중치 유사도  |
| `trend_keyword_overlap`    | 도서 키워드와 전달 트렌드 키워드의 공통 키워드 수 |

---

## 핵심 아이디어: TF-IDF × TextRank 트렌드 피처

도서 대출 수요는 단순히 과거 대출량만으로 설명되지 않는 경우가 있다. 특정 사회적 이슈가 부각되거나 미디어에서 특정 주제가 집중 조명될 때, 해당 주제와 관련된 도서의 대출 수요가 증가할 수 있다.

기존 Lag 피처는 이러한 트렌드 변화를 이미 수요가 증가한 이후에야 반영할 수 있다는 한계가 있다. 이를 보완하기 위해 본 프로젝트에서는 도서 내용과 사회적 트렌드 키워드 간의 유사도를 수치화하는 피처를 설계하였다.

1 계산 방식

keyword_trend_similarity
= Σ(book_kw_weight_i × monthly_kw_weight_i), i ∈ 교집합 키워드

예를 들어 다음과 같은 경우를 생각할 수 있다.

도서 키워드:
[지구(0.8), 생명(0.6), 기후(0.5)]

전달 트렌드 키워드:
[생명(0.9), 사랑(0.7), 환경(0.6)]

공통 키워드는 생명 하나이므로 다음과 같이 계산된다.

keyword_trend_similarity = 0.6 × 0.9 = 0.54
trend_keyword_overlap = 1

이 값이 클수록 해당 도서의 내용이 최근 사회적 트렌드와 밀접하게 연결되어 있음을 의미하며, 모델은 이를 수요 증가의 신호로 학습한다.

2. 데이터 누수 방지

트렌드 키워드는 반드시 예측 대상 월의 전달 데이터만 사용한다.

예측 대상 월: 2024년 3월
사용 가능한 트렌드 키워드: 2024년 2월 키워드
사용 금지: 2024년 3월 키워드

이를 통해 미래 정보가 피처에 포함되는 것을 방지한다.

## 타겟 변수

본 프로젝트는 두 가지 타겟 변수를 사용한다.

| 변수명                | 범위  | 생성 방법                                               | 용도                       |
| ------------------ | --- | --------------------------------------------------- | ------------------------ |
| `demand_score`     | 0~1 | `rank_gain × 0.5 + loan_ratio × 0.5 → MinMaxScaler` | 주 학습 타겟                  |
| `aux_target_log1p` | 0~  | `np.log1p(다음 달 실제 대출 건수)`                           | 나이브 Baseline 및 실제 건수 비교용 |

주의할 점은 demand_score는 log1p 변환값이 아니라 0~1 정규화 점수라는 것이다.

실제 대출 건수로 역변환할 때는 반드시 aux_target_log1p에 np.expm1()을 적용해야 한다.

actual_loan_count = np.expm1(aux_target_log1p)

---

## 데이터 분할 전략

본 프로젝트는 랜덤 분할이 아닌 시간 기반 분할을 사용한다.

랜덤 분할을 사용할 경우 미래 데이터가 과거 학습에 섞이는 데이터 누수가 발생할 수 있다. 따라서 과거 데이터로 미래 수요를 예측하는 실제 서비스 환경과 유사하게 분할하였다.

| Split      | 기간              |     행 수 |    비율 | 용도                  |
| ---------- | --------------- | ------: | ----: | ------------------- |
| Train      | 202301 ~ 202506 | 83,372행 | 79.7% | 모델 학습 및 인코더·정규화 fit |
| Validation | 202507 ~ 202509 | 10,475행 | 10.0% | 하이퍼파라미터 튜닝 및 모델 선택  |
| Test       | 202510 ~ 202603 | 10,725행 | 10.2% | 최종 성능 평가            |

인코더와 정규화 도구는 반드시 Train 셋에서만 fit하고, Validation/Test 셋에는 transform만 적용한다.

---

## 사용 모델

본 프로젝트에서는 다음 네 가지 모델을 사용하였다.

| 모델                | 유형                | 선택 이유                            | 주요 설정                                                                        |
| ----------------- | ----------------- | -------------------------------- | ---------------------------------------------------------------------------- |
| Linear Regression | 선형 모델             | Baseline, 해석 용이                  | 기본 설정                                                                        |
| Random Forest     | 트리 앙상블            | 비선형 학습, Feature Importance 확인 가능 | `n_estimators=100`, `random_state=42`                                        |
| XGBoost           | Gradient Boosting | 표 형식 데이터에서 높은 성능, 튜닝 가능          | 최적: `n_estimators=300`, `max_depth=4`, `learning_rate=0.01`, `subsample=0.7` |
| MLP               | 신경망               | 딥러닝 선택 과제, TensorFlow + Colab 구현 | `256 → 128 → 64 → 1`, EarlyStopping                                          |

---

## 모델 A vs 모델 B 실험 설계

핵심 아이디어인 TF-IDF × TextRank 트렌드 피처와 전체 피처 엔지니어링의 효과를 검증하기 위해 두 가지 모델 구성을 비교하였다.

| 모델   | 사용 피처        | 목적                                            |
| ---- | ------------ | --------------------------------------------- |
| 모델 A | Lag 피처만 사용   | 순수 시계열 패턴만으로 예측하는 Baseline                    |
| 모델 B | 전체 62개 피처 사용 | 트렌드, 도서 메타, 인구통계, Hot Trend, Co-loan 피처 효과 검증 |

PoC 검증 기준은 다음과 같다.

모델 B의 RMSE < 모델 A의 RMSE
→ TF-IDF × TextRank 트렌드 피처 및 전체 피처 구성이 예측에 기여한다고 판단

---

## 평가 지표

회귀 문제이므로 다음 세 가지 지표를 사용한다.

| 지표   | 수식                    | 선택 이유                   |   |                           |
| ---- | --------------------- | ----------------------- | - | ------------------------- |
| MAE  | `(1/n)Σ               | yᵢ - ŷᵢ                 | ` | 이상치에 덜 민감하고 실제 오차 해석이 직관적 |
| RMSE | `√((1/n)Σ(yᵢ - ŷᵢ)²)` | 큰 오차에 더 큰 패널티를 주는 표준 지표 |   |                           |
| R²   | `1 - SS_res / SS_tot` | 전체 분산 중 모델이 설명하는 비율     |   |                           |

단, 도서 대출 데이터는 월별 자기상관이 강하기 때문에 R²만으로 모델 성능을 판단하지 않는다.

따라서 본 프로젝트에서는 나이브 Baseline 대비 MAE 개선량을 함께 제시한다.

---

## 나이브 Baseline 비교

나이브 Baseline은 별도의 학습 없이 다음과 같이 예측하는 가장 단순한 방법이다.

지난달 대출 수 = 다음 달 대출 수

실험 결과는 다음과 같다.

| 방법                     |     R² |   MAE | 나이브 대비 개선 |
| ---------------------- | -----: | ----: | --------: |
| 나이브 Baseline           | 0.9224 | 55.1건 |       기준선 |
| Linear Regression 모델 B | 0.9408 | 48.7건 |     -6.4건 |
| Random Forest 모델 B     | 0.9446 | 46.6건 |     -8.5건 |
| XGBoost tuned 모델 B     | 0.9492 | 41.9건 |    -13.2건 |

XGBoost tuned 모델은 나이브 Baseline 대비 MAE를 55.1건에서 41.9건으로 낮추어, 평균 오차를 13.2건 개선하였다.

---

## 모델 A vs 모델 B 결과

Validation 셋에서 모델 A와 모델 B를 비교한 결과는 다음과 같다.

| 모델            | 알고리즘              |    MAE |   RMSE |     R² |
| ------------- | ----------------- | -----: | -----: | -----: |
| 모델 A Lag only | Linear Regression | 0.0071 | 0.0103 | 0.9231 |
| 모델 A Lag only | Random Forest     | 0.0064 | 0.0098 | 0.9299 |
| 모델 A Lag only | XGBoost           | 0.0065 | 0.0106 | 0.9182 |
| 모델 B 전체 피처    | Linear Regression | 0.0052 | 0.0083 | 0.9497 |
| 모델 B 전체 피처    | Random Forest     | 0.0044 | 0.0074 | 0.9605 |
| 모델 B 전체 피처    | XGBoost           | 0.0047 | 0.0083 | 0.9496 |

모델 B가 모든 알고리즘에서 모델 A보다 우수한 성능을 보였다.

Best RMSE 기준으로 모델 A의 0.0098에서 모델 B의 0.0074로 개선되어 약 24.5% 향상되었다.

이는 TF-IDF × TextRank 트렌드 피처와 전체 피처 구성이 예측 성능 향상에 실질적으로 기여했다는 PoC 검증 결과이다.

---

## XGBoost 하이퍼파라미터 튜닝

기본 XGBoost 모델에서 출발하여 4가지 파라미터 조합을 실험하였다.

| 조합      | n_estimators | max_depth | learning_rate | subsample | Val RMSE | Val R² |
| ------- | -----------: | --------: | ------------: | --------: | -------: | -----: |
| 기본      |          100 |         6 |          0.30 |       1.0 |   0.0083 | 0.9496 |
| 조합 1    |          200 |         4 |          0.05 |       0.8 |   0.0076 | 0.9581 |
| 조합 2    |          300 |         6 |          0.05 |       0.8 |   0.0079 | 0.9552 |
| 조합 3    |          200 |         6 |          0.01 |       0.9 |   0.0080 | 0.9539 |
| 조합 4 최적 |          300 |         4 |          0.01 |       0.7 |   0.0074 | 0.9600 |

최적 파라미터는 다음과 같다.

n_estimators = 300
max_depth = 4
learning_rate = 0.01
subsample = 0.7

트리 깊이를 제한하고, 낮은 학습률로 정밀하게 학습하며, 데이터 샘플링으로 다양성을 확보한 조합이 가장 좋은 성능을 보였다.

---

## 최종 Test 셋 평가

모든 모델 설계가 완료된 후 Test 셋에 단 1회 평가하였다.

| 모델                 |    MAE |   RMSE |     R² |
| ------------------ | -----: | -----: | -----: |
| Random Forest 모델 B | 0.0053 | 0.0092 | 0.9189 |
| XGBoost tuned 모델 B | 0.0050 | 0.0086 | 0.9297 |

최종 Test 셋 기준으로 XGBoost tuned 모델이 모든 지표에서 Random Forest보다 우수한 성능을 기록하였다.

최종 최고 성능 모델: XGBoost tuned
Test MAE: 0.0050
Test RMSE: 0.0086
Test R²: 0.9297

---

## MLP 딥러닝 실험

TensorFlow와 Google Colab 환경에서 MLP 모델을 추가로 실험하였다.

| 설정            | 값                                                                                                                                                    |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 구조            | Input(61) → Dense(256, ReLU) → BatchNormalization → Dropout(0.3) → Dense(128, ReLU) → BatchNormalization → Dropout(0.2) → Dense(64, ReLU) → Dense(1) |
| 총 파라미터        | 58,625개                                                                                                                                              |
| Optimizer     | Adam, learning_rate=0.001                                                                                                                            |
| EarlyStopping | patience=10, monitor=val_loss, restore_best_weights=True                                                                                             |
| 실제 학습 Epoch   | 15 epoch                                                                                                                                             |
| 정규화           | StandardScaler                                                                                                                                       |
MPL 최종 결과는 다음과 같다.

| 모델      |     R² |    MAE |   RMSE |
| ------- | -----: | -----: | -----: |
| MLP 딥러닝 | 0.9049 | 0.1132 | 0.1466 |

MLP는 XGBoost보다 낮은 성능을 보였지만, 딥러닝 구조가 도서 대출 수요 예측 과제에 적용 가능하다는 점을 확인하였다.

## Feature Importance 분석

XGBoost Feature Importance 분석 결과, 상위 피처는 다음과 같다.

| 순위 | 피처명         |    중요도 | 해석                    |
| -: | ----------- | -----: | --------------------- |
|  1 | `rank_lag1` | 약 0.40 | 직전달 인기 순위, 강한 자기상관 반영 |
|  2 | `loan_lag1` | 약 0.18 | 직전달 대출 건수, 단기 모멘텀     |
|  3 | `loan_mean` | 약 0.10 | 6개월 평균 대출 건수, 중기 트렌드  |
|  4 | `loan_max`  | 약 0.04 | 최대 대출 실적              |
|  5 | `rank_lag5` | 약 0.03 | 5개월 전 순위, 중장기 패턴      |

상위 피처는 대부분 lag/rank 계열로, 도서 대출 데이터의 강한 월별 자기상관을 보여준다.

그 외에도 female_ratio, loanCnt_total, is_vacation 등이 Top 20에 포함되어, 인구통계·이용통계·시간 피처도 예측에 보조적으로 기여함을 확인하였다.

---

## 핵심 결론

본 프로젝트의 핵심 결론은 다음과 같다.

1. 도서 대출 수요는 월별 자기상관이 강하여 Lag 피처만으로도 높은 예측 가능성을 가진다.
2. 전체 62개 피처를 사용한 모델 B가 Lag-only 모델 A보다 모든 알고리즘에서 우수한 성능을 보였다.
3. 모델 B는 모델 A 대비 Best RMSE 기준 약 24.5% 향상을 달성하였다.
4. TF-IDF × TextRank 기반 트렌드 피처는 예측 성능 향상에 실질적으로 기여하였다.
5. XGBoost tuned 모델이 최종 Test 셋에서 가장 좋은 성능을 달성하였다.
6. XGBoost tuned 모델은 나이브 Baseline 대비 MAE를 13.2건 개선하였다.
7. MLP 딥러닝 모델은 XGBoost보다 낮은 성능을 보였지만, 딥러닝 적용 가능성을 확인하였다.
8. 시간 기반 분할과 prev_yyyymm 기준 피처 생성을 통해 데이터 누수를 방지하였다.

---

## 한계점 및 개선 방향

### 1 데이터 한계
전체 12,821개 ISBN 중 1,030개만 상세 데이터를 확보하였다.
나머지 ISBN의 NLP, 인구통계, co-loan 피처는 기본값으로 처리되었다.
수집 기간이 2023~2025년 3개년으로 제한되어 장기 시계열 학습에는 한계가 있다.
### 2 모델 한계
XGBoost 하이퍼파라미터 튜닝은 4가지 수동 조합에 한정되었다.
Grid Search, Random Search, Bayesian Optimization을 적용하면 추가 성능 향상이 가능하다.
신간 도서에 대한 Cold Start Problem은 아직 해결하지 못했다.
MLP는 기본 구조만 실험했으므로 아키텍처 최적화 여지가 있다.
### 3 해석 한계
NLP 피처의 실제 기여도는 전체 ISBN 재수집 이후 추가 ablation 실험으로 재검증할 필요가 있다.
demand_score는 실제 대출 건수 자체가 아니라 rank_gain과 loan_ratio를 결합한 정규화 점수이므로, 실제 건수 예측과는 해석상 차이가 있다.

---

## 윤리 및 공정성 고려

모델 예측값을 도서 구매·추천·폐기 의사결정에 직접 사용할 경우 다음과 같은 문제가 발생할 수 있다.

• 과거 이력이 많은 인기 도서에 예측이 편향될 수 있다.
• 신간, 비주류 도서, 소수 언어 도서, 지역 향토 자료가 불이익을 받을 수 있다.
• 대출 수요가 낮다고 해서 보존 가치가 낮은 것은 아니다.

따라서 모델 예측값은 최종 의사결정의 유일한 기준이 아니라, 사서의 전문적 판단과 함께 사용하는 참고 지표로 활용해야 한다.

---

## 도서관 운영 활용 방안

본 프로젝트는 에측 결과는 다음과 같은 도서관 운영 의사결정에 활용될 수 있다.

| 활용 영역     | 활용 방식                                |
| --------- | ------------------------------------ |
| 장서 구매     | 다음 달 수요가 높을 것으로 예상되는 도서의 복본 구매 검토    |
| 추천 서비스    | 현재 인기 도서가 아니라 미래 수요 증가 가능성이 높은 도서 추천 |
| 급상승 도서 대응 | 수요 급증 예상 도서를 사전에 파악하여 입고·전시 대응       |
| 계절별 전시    | 방학, 학기 시작, 연말 등 시기별 수요 변화 반영         |
| 프로그램 기획   | 트렌드 키워드 기반 북큐레이션, 강연, 독서 프로그램 기획     |
| 장서 관리     | 장기 미대출 도서 중 미래 수요가 낮은 도서 검토          |
| 업무량 예측    | 특정 기간 대출·반납 업무량 증가에 대비               |

---

## 프로젝트 구조

```text
team8/
├── data/
│   ├── raw/              # 원본 데이터 (Git 미포함, API 수집 후 생성)
│   ├── processed/        # features_book.csv (전처리 후 생성)
│   ├── dataset.py        # API 데이터 수집
│   ├── process.py        # Feature Engineering (62개 피처)
│   ├── train.py          # 모델 학습 (모델A vs B)
│   ├── tune.py           # XGBoost 하이퍼파라미터 튜닝
│   └── evaluate.py       # 최종 평가 + 시각화
├── output/               # 시각화 PNG + tune_results.json
├── review_experiments.py # 나이브 baseline, 누수 검증
├── 기계학습기초_team8_MLP.ipynb  # MLP 딥러닝 (Google Colab)
├── requirements.txt
├── .env                  # API 키 (Git 미포함)
└── README.md
```

---

## 실행 전 준비

프로젝트 루트에 `.env` 파일을 생성하고 도서관정보나루 API 키를 설정한다.

```env
LIBRARY_API_KEY=발급받은_API_KEY
```

필요한 Python 패키지는 다음과 같다.

```text
pandas
numpy
requests
python-dotenv
scikit-learn
xgboost
matplotlib
tensorflow
keras
```

---

## 실행 방법

### 데이터 수

프로젝트 루트에서 다음 명령어를 실행한다.

```bash
python data\dataset.py --year-start 2023 --year-end 2025 --usage-limit 1000
```
출력:

data/raw/

### 전처리 및 피처 생성

```bash
python data/process.py --window-size 6
```
출력:

data/processed/features_book.csv
data/processed/feature_info.json

### 모델 학습

```bash
python data/train.py
```

출력:
모델 A vs 모델 B 성능 비교
Linear Regression, Random Forest, XGBoost 결과

### XGBoost 하이퍼파라미터 튜닝

```bash
python data/tune.py
```

출력:

output/tune_results.json

### 최종 평가 및 시각화

```bash
python data/evaluate.py
```

출력:
output/feature_importance.png
output/scatter_plot.png
output/model_comparison.png

### 추가 검증

```bash
python review_experiments.py
```

출력:

나이브 Baseline 비교
누수 후보 피처 제거 실험
과적합 검증

### MLP 딥러닝 실험

Google Colab에서 다음 노트북을 실행한다.

기계학습기초_team8_MLP.ipynb

출력:

MLP 학습 결과
학습 곡선
Test 성능

---

## 주요 결과

| 파일명                                | 설명                                |
| ---------------------------------- | --------------------------------- |
| `data/processed/features_book.csv` | 모델 학습용 최종 피처 데이터                  |
| `data/processed/feature_info.json` | 인코더 및 정규화 정보                      |
| `output/tune_results.json`         | XGBoost 튜닝 결과                     |
| `output/feature_importance.png`    | XGBoost Feature Importance Top 20 |
| `output/scatter_plot.png`          | 실제값 vs 예측값 산점도                    |
| `output/model_comparison.png`      | 최종 모델 성능 비교 그래프                   |
| `review_experiments.py`            | 나이브 Baseline, 누수 검증, 과적합 분석       |
| `기계학습기초_team8_MLP.ipynb`           | MLP 딥러닝 실험 노트북                    |

---

## 재현 가능성

재현 가능성을 위해 다음 기준을 적용하였다.

random_state = 42
window_size = 6
데이터 분할 = 시간 기반 분할
인코더 fit 기준 = Train set
정규화 fit 기준 = Train set
MLP seed = tf.random.set_seed(42)

단, API 수집 데이터는 도서관정보나루 서버 상태와 rate limit의 영향을 받을 수 있으므로 완전히 동일한 raw 데이터 수집 결과가 항상 보장되지는 않는다.

---

## 주의 사항

.env 파일은 Git에 포함하지 않는다.
data/raw/의 원본 데이터는 직접 수정하지 않는다.
모델 학습 전 반드시 data/process.py를 먼저 실행해야 한다.
랜덤 Split은 사용하지 않는다.
Validation/Test 데이터로 인코더나 스케일러를 fit하지 않는다.
트렌드 피처는 반드시 target_yyyymm이 아닌 prev_yyyymm 기준으로 생성한다.
demand_score에는 np.expm1()을 적용하지 않는다.
실제 대출 건수 복원이 필요한 경우 aux_target_log1p에만 np.expm1()을 적용한다.
폐기 의사결정은 모델 예측만으로 판단하지 않고 보존 가치와 희소성을 함께 고려해야 한다.

---

## 최종 요약

본 프로젝트는 도서관정보나루 공개 API를 활용하여 다음 달 도서 대출 수요를 예측하는 머신러닝 파이프라인을 구축하였다.

최종 데이터셋은 104,572행, 62개 피처로 구성되며, 시간 기반 분할을 적용하여 데이터 누수를 방지하였다.

핵심 실험인 모델 A와 모델 B 비교 결과, 전체 62개 피처를 사용한 모델 B가 Lag 피처만 사용한 모델 A보다 우수한 성능을 보였다. 특히 TF-IDF × TextRank 기반 트렌드 키워드 유사도 피처는 도서 내용과 사회적 트렌드의 관련성을 수치화하여 예측 성능 향상에 기여하였다.

최종 최고 성능은 XGBoost tuned 모델이 달성하였다.

Validation R²: 0.9600
Test R²: 0.9297
Test RMSE: 0.0086
나이브 Baseline 대비 MAE 개선: 13.2건

이를 통해 본 프로젝트는 단순한 인기 도서 분석을 넘어, 도서관의 장서 구매, 추천, 전시, 프로그램 기획, 운영 자원 배분을 지원할 수 있는 미래 수요 예측 기반 의사결정 시스템으로 확장 가능함을 확인하였다.

## 상세 문서

데이터 수집 API, 저장 파일, 컬럼 구성, 실행 옵션에 대한 상세 내용은 아래 문서를 참고한다.

- [data/README.md](data/README.md)

---

## 데이터 출처

본 프로젝트는 도서관정보나루(Library BigData) 공개 API를 활용한다.

[도서관정보나루](https://www.data4library.kr?utm_source=chatgpt.com)

---

## License

본 프로젝트의 소스코드는 MIT License를 따른다.

단, 도서관정보나루 API를 통해 수집한 데이터의 이용 조건은 도서관정보나루 및 해당 데이터 제공 기관의 정책을 따른다.
