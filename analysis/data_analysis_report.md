# Sunergy AI Raw Data Analysis

## Scope

This analysis covers the five UTF-8 CSV files in `data/raw`: Gwangju ML training, Jeju weather/status, Jeju solar prediction training, national solar prediction training, and KPX 2025 regional solar/wind generation.

Assumptions:

- Rows are treated as hourly observations unless the source explicitly says otherwise.
- KPX `거래시간` values 1-24 are converted to hour indexes 0-23 for coverage checks.
- Capacity factor is calculated as `sum(hourly MWh) / sum(hourly MW)` for datasets with hourly capacity.
- Null precipitation/snow/radiation/sunshine values are not automatically imputed; they may represent structural zeroes or missing source observations.

## Dataset And Grain Summary

| dataset_id        | rows   | columns | date_min            | date_max            | unique_regions | unique_fuels | generation_sum | generation_zero_rate | key_duplicate_rows |
| ----------------- | ------ | ------- | ------------------- | ------------------- | -------------- | ------------ | -------------- | -------------------- | ------------------ |
| gwangju_ml        | 32084  | 29      | 2017-01-01 08:00:00 | 2023-11-30 18:00:00 |                |              | 431,006.73     | 0.00%                | 0                  |
| jeju_status       | 55848  | 10      | 2018-01-01 00:00:00 | 2024-05-31 23:00:00 | 1.0            |              | 2,126,601.09   | 15.70%               | 0                  |
| jeju_training     | 52248  | 16      | 2019-01-01 00:00:00 | 2024-12-31 23:00:00 | 1.0            |              | 2,293,964.68   | 10.05%               | 0                  |
| national_training | 806408 | 15      | 2020-01-01 00:00:00 | 2024-12-31 23:00:00 | 17.0           |              | 45,069,736.35  | 21.25%               | 66976              |
| kpx_2025          | 166440 | 5       | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 18.0           | 2.0          | 16,168,725.68  | 17.75%               | 0                  |

## Main Findings

- National training data still grows materially after hourly-key deduplication: generation rises from 5,079,667 MWh in 2020 to 10,544,615 MWh in 2024 (107.6%). The raw 2024 sum is 15,566,893 MWh, inflated by 47.6% versus the key-deduped total.
- The largest 2024 national-training solar regions are 전남 (3,561,917 MWh), 충남 (1,603,179 MWh), 전북 (1,058,200 MWh), 경북 (1,011,031 MWh), 강원 (807,045 MWh).
- KPX 2025 contains both solar and wind traded generation: 태양광 12,522,309 MWh, 풍력 3,646,417 MWh.
- Jeju training and key-deduped national rows reconcile almost exactly: 55/60 exact-match months, mean absolute monthly difference 0.01%. The large Jeju gaps are from `jeju_status`, with maximum monthly difference 118.1% in months where `jeju_status` has target-generation nulls.
- The strongest single-feature correlations with generation are mostly solar-resource/capacity fields: gwangju_ml: 일사 (0.914); jeju_status: 일사량 (0.823); jeju_training: 이용률 (0.959); national_training: 설비용량(MW) (0.554); kpx_2025: 거래시간 (0.056).

## Data Quality Findings

| dataset_id        | severity | issue                     | evidence                                                                                                                                       | impact                                                                                                                         | recommendation                                                                                                         |
| ----------------- | -------- | ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| national_training | Critical | Duplicate candidate grain | 66,976 rows (8.31%) duplicate the expected key 시도명, 발전일자.                                                                                      | The expected hourly grain is not unique, so joins and aggregates may double-count.                                             | Decide the authoritative record per key and enforce uniqueness.                                                        |
| jeju_status       | High     | Missing target generation | 1,735 rows (3.11%) have null 태양광 발전량(MWh).                                                                                                     | Missing target values reduce usable supervised-learning rows and can understate monthly generation sums.                       | Exclude or impute only with documented source semantics; add a not-null target test for finalized training sets.       |
| national_training | High     | Exact duplicate rows      | 14,032 rows (1.74%) are exact duplicates.                                                                                                      | Duplicate facts can inflate generation totals and bias model training.                                                         | Deduplicate at ingestion and add an exact-row duplicate test.                                                          |
| jeju_status       | Medium   | Hourly time-series gaps   | 384 missing group-hours out of 56,232 expected (0.68%).                                                                                        | Missing hours can bias seasonality, daily totals, and model validation splits.                                                 | Profile gaps by group/date before filling; add expected-hour coverage tests.                                           |
| jeju_training     | Medium   | High missingness          | 적설(cm) is null in 51,825 rows (99.19%).                                                                                                        | High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.         | Document null semantics and convert structural zeroes separately from true missing values.                             |
| jeju_training     | Medium   | High missingness          | 강수량(mm) is null in 45,871 rows (87.79%).                                                                                                       | High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.         | Document null semantics and convert structural zeroes separately from true missing values.                             |
| jeju_training     | Medium   | High missingness          | 일조(hr) is null in 23,784 rows (45.52%).                                                                                                        | High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.         | Document null semantics and convert structural zeroes separately from true missing values.                             |
| jeju_training     | Medium   | High missingness          | 지표면일사량 is null in 23,725 rows (45.41%).                                                                                                        | High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.         | Document null semantics and convert structural zeroes separately from true missing values.                             |
| jeju_training     | Medium   | Hourly time-series gaps   | 360 missing group-hours out of 52,608 expected (0.68%).                                                                                        | Missing hours can bias seasonality, daily totals, and model validation splits.                                                 | Profile gaps by group/date before filling; add expected-hour coverage tests.                                           |
| jeju_training     | Medium   | Missing target generation | 31 rows (0.06%) have null 태양광 발전량 합계(MWh).                                                                                                     | Missing target values reduce usable supervised-learning rows and can understate monthly generation sums.                       | Exclude or impute only with documented source semantics; add a not-null target test for finalized training sets.       |
| national_training | Medium   | High missingness          | 적설량(mm) is null in 790,155 rows (97.98%).                                                                                                      | High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.         | Document null semantics and convert structural zeroes separately from true missing values.                             |
| national_training | Medium   | High missingness          | 강우량(mm) is null in 723,553 rows (89.73%).                                                                                                      | High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.         | Document null semantics and convert structural zeroes separately from true missing values.                             |
| national_training | Medium   | High missingness          | 일사량 is null in 366,724 rows (45.48%).                                                                                                          | High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.         | Document null semantics and convert structural zeroes separately from true missing values.                             |
| national_training | Medium   | High missingness          | 일조(hr) is null in 366,427 rows (45.44%).                                                                                                       | High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.         | Document null semantics and convert structural zeroes separately from true missing values.                             |
| national_training | Medium   | Hourly time-series gaps   | 5,984 missing group-hours out of 745,416 expected (0.80%).                                                                                     | Missing hours can bias seasonality, daily totals, and model validation splits.                                                 | Profile gaps by group/date before filling; add expected-hour coverage tests.                                           |
| national_training | Medium   | Missing target generation | 527 rows (0.07%) have null 발전량(MWh).                                                                                                           | Missing target values reduce usable supervised-learning rows and can understate monthly generation sums.                       | Exclude or impute only with documented source semantics; add a not-null target test for finalized training sets.       |
| gwangju_ml        | Low      | Non-24-hour temporal grid | Rows occur in 15 hour-of-day values (6-20), so 28,503 apparent 24-hour gaps should be treated as source filtering, not automatic missing rows. | Daily totals and model splits need source-aware coverage rules; filling all missing night hours may create artificial records. | Document the intended active-hour grain and build coverage tests against expected active hours, not full 24-hour days. |

## Deduplication Impact

| dataset_id        | year | raw_rows | exact_dedup_rows | key_dedup_rows | raw_generation_mwh | exact_dedup_generation_mwh | key_dedup_generation_mwh | raw_minus_key_dedup_mwh | raw_inflation_vs_key_dedup_pct |
| ----------------- | ---- | -------- | ---------------- | -------------- | ------------------ | -------------------------- | ------------------------ | ----------------------- | ------------------------------ |
| gwangju_ml        | 2017 | 4549     | 4549             | 4549           | 40,733.34          | 40,733.34                  | 40,733.34                | 0.00                    | 0.00%                          |
| gwangju_ml        | 2018 | 4618     | 4618             | 4618           | 47,731.63          | 47,731.63                  | 47,731.63                | 0.00                    | 0.00%                          |
| gwangju_ml        | 2019 | 4649     | 4649             | 4649           | 60,036.63          | 60,036.63                  | 60,036.63                | 0.00                    | 0.00%                          |
| gwangju_ml        | 2020 | 4658     | 4658             | 4658           | 68,005.22          | 68,005.22                  | 68,005.22                | 0.00                    | 0.00%                          |
| gwangju_ml        | 2021 | 4597     | 4597             | 4597           | 67,050.16          | 67,050.16                  | 67,050.16                | 0.00                    | 0.00%                          |
| gwangju_ml        | 2022 | 4603     | 4603             | 4603           | 74,315.58          | 74,315.58                  | 74,315.58                | 0.00                    | 0.00%                          |
| gwangju_ml        | 2023 | 4410     | 4410             | 4410           | 73,134.17          | 73,134.17                  | 73,134.17                | 0.00                    | 0.00%                          |
| jeju_status       | 2018 | 8760     | 8760             | 8760           | 170,661.05         | 170,661.05                 | 170,661.05               | 0.00                    | 0.00%                          |
| jeju_status       | 2019 | 8760     | 8760             | 8760           | 267,537.28         | 267,537.28                 | 267,537.28               | 0.00                    | 0.00%                          |
| jeju_status       | 2020 | 8760     | 8760             | 8760           | 339,461.72         | 339,461.72                 | 339,461.72               | 0.00                    | 0.00%                          |
| jeju_status       | 2021 | 8760     | 8760             | 8760           | 358,841.93         | 358,841.93                 | 358,841.93               | 0.00                    | 0.00%                          |
| jeju_status       | 2022 | 8760     | 8760             | 8760           | 410,589.69         | 410,589.69                 | 410,589.69               | 0.00                    | 0.00%                          |
| jeju_status       | 2023 | 8760     | 8760             | 8760           | 493,658.66         | 493,658.66                 | 493,658.66               | 0.00                    | 0.00%                          |
| jeju_status       | 2024 | 3288     | 3288             | 3288           | 85,850.76          | 85,850.76                  | 85,850.76                | 0.00                    | 0.00%                          |
| jeju_training     | 2019 | 8760     | 8760             | 8760           | 267,537.28         | 267,537.28                 | 267,537.28               | 0.00                    | 0.00%                          |
| jeju_training     | 2020 | 8784     | 8784             | 8784           | 339,563.65         | 339,563.65                 | 339,563.65               | 0.00                    | 0.00%                          |
| jeju_training     | 2021 | 8760     | 8760             | 8760           | 358,841.93         | 358,841.93                 | 358,841.93               | 0.00                    | 0.00%                          |
| jeju_training     | 2022 | 8760     | 8760             | 8760           | 410,589.69         | 410,589.69                 | 410,589.69               | 0.00                    | 0.00%                          |
| jeju_training     | 2023 | 8760     | 8760             | 8760           | 493,658.66         | 493,658.66                 | 493,658.66               | 0.00                    | 0.00%                          |
| jeju_training     | 2024 | 8424     | 8424             | 8424           | 423,773.47         | 423,773.47                 | 423,773.47               | 0.00                    | 0.00%                          |
| national_training | 2020 | 149328   | 149328           | 149328         | 5,079,666.77       | 5,079,666.77               | 5,079,666.77             | 0.00                    | 0.00%                          |
| national_training | 2021 | 148920   | 148920           | 148920         | 6,390,371.76       | 6,390,371.76               | 6,390,371.76             | 0.00                    | 0.00%                          |
| national_training | 2022 | 148920   | 148920           | 148920         | 8,361,447.18       | 8,361,447.18               | 8,361,447.18             | 0.00                    | 0.00%                          |
| national_training | 2023 | 148920   | 148920           | 148920         | 9,671,358.11       | 9,671,358.11               | 9,671,358.11             | 0.00                    | 0.00%                          |
| national_training | 2024 | 210320   | 196288           | 143344         | 15,566,892.53      | 15,566,666.76              | 10,544,615.35            | 5,022,277.18            | 47.63%                         |
| kpx_2025          | 2025 | 166440   | 166440           | 166440         | 16,168,725.68      | 16,168,725.68              | 16,168,725.68            | 0.00                    | 0.00%                          |

## Temporal Coverage

| dataset_id        | groups | min_date            | max_date            | observed_hours | expected_hours | missing_hours | missing_hour_rate |
| ----------------- | ------ | ------------------- | ------------------- | -------------- | -------------- | ------------- | ----------------- |
| gwangju_ml        | 1      | 2017-01-01 08:00:00 | 2023-11-30 18:00:00 | 32084          | 60587          | 28503         | 47.04%            |
| jeju_status       | 1      | 2018-01-01 00:00:00 | 2024-05-31 23:00:00 | 55848          | 56232          | 384           | 0.68%             |
| jeju_training     | 1      | 2019-01-01 00:00:00 | 2024-12-31 23:00:00 | 52248          | 52608          | 360           | 0.68%             |
| kpx_2025          | 19     | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 166440         | 166440         | 0             | 0.00%             |
| national_training | 17     | 2020-01-01 00:00:00 | 2024-12-31 23:00:00 | 739432         | 745416         | 5984          | 0.80%             |

## Missingness

| dataset_id        | column       | null_count | null_rate |
| ----------------- | ------------ | ---------- | --------- |
| jeju_status       | 태양광 발전량(MWh) | 1735       | 3.11%     |
| jeju_training     | 적설(cm)       | 51825      | 99.19%    |
| jeju_training     | 강수량(mm)      | 45871      | 87.79%    |
| jeju_training     | 일조(hr)       | 23784      | 45.52%    |
| jeju_training     | 지표면일사량       | 23725      | 45.41%    |
| jeju_training     | 풍속           | 47         | 0.09%     |
| jeju_training     | 전운량(10분위)    | 42         | 0.08%     |
| jeju_training     | 전운량(3분위)     | 42         | 0.08%     |
| jeju_training     | 이용률          | 31         | 0.06%     |
| national_training | 적설량(mm)      | 790155     | 97.98%    |
| national_training | 강우량(mm)      | 723553     | 89.73%    |
| national_training | 일사량          | 366724     | 45.48%    |
| national_training | 일조(hr)       | 366427     | 45.44%    |
| national_training | 풍속           | 903        | 0.11%     |
| national_training | 적운량(10분위)    | 734        | 0.09%     |
| national_training | 적운량(3분위)     | 734        | 0.09%     |
| national_training | 발전량(MWh)     | 527        | 0.07%     |

Target-generation missingness by month:

| dataset_id        | month   | rows  | target_nulls | target_null_rate | generation_mwh |
| ----------------- | ------- | ----- | ------------ | ---------------- | -------------- |
| jeju_status       | 2023-12 | 744   | 31           | 4.17%            | 22,937.39      |
| jeju_status       | 2024-01 | 744   | 360          | 48.39%           | 12,902.42      |
| jeju_status       | 2024-02 | 672   | 144          | 21.43%           | 23,699.06      |
| jeju_status       | 2024-03 | 648   | 456          | 70.37%           | 11,115.39      |
| jeju_status       | 2024-04 | 552   | 264          | 47.83%           | 19,565.55      |
| jeju_status       | 2024-05 | 672   | 480          | 71.43%           | 18,568.34      |
| jeju_training     | 2023-12 | 744   | 31           | 4.17%            | 22,937.39      |
| national_training | 2023-12 | 12648 | 527          | 4.17%            | 454,976.96     |

## Generation And Capacity

Raw annual generation by dataset follows. For `national_training` 2024, use the key-deduped values in the deduplication section for trend interpretation.

| dataset_id        | year | generation_mwh |
| ----------------- | ---- | -------------- |
| gwangju_ml        | 2017 | 40,733.34      |
| gwangju_ml        | 2018 | 47,731.63      |
| gwangju_ml        | 2019 | 60,036.63      |
| gwangju_ml        | 2020 | 68,005.22      |
| gwangju_ml        | 2021 | 67,050.16      |
| gwangju_ml        | 2022 | 74,315.58      |
| gwangju_ml        | 2023 | 73,134.17      |
| jeju_status       | 2018 | 170,661.05     |
| jeju_status       | 2019 | 267,537.28     |
| jeju_status       | 2020 | 339,461.72     |
| jeju_status       | 2021 | 358,841.93     |
| jeju_status       | 2022 | 410,589.69     |
| jeju_status       | 2023 | 493,658.66     |
| jeju_status       | 2024 | 85,850.76      |
| jeju_training     | 2019 | 267,537.28     |
| jeju_training     | 2020 | 339,563.65     |
| jeju_training     | 2021 | 358,841.93     |
| jeju_training     | 2022 | 410,589.69     |
| jeju_training     | 2023 | 493,658.66     |
| jeju_training     | 2024 | 423,773.47     |
| kpx_2025          | 2025 | 16,168,725.68  |
| national_training | 2020 | 5,079,666.77   |
| national_training | 2021 | 6,390,371.76   |
| national_training | 2022 | 8,361,447.18   |
| national_training | 2023 | 9,671,358.11   |
| national_training | 2024 | 15,566,892.53  |

Top 2024 national-training regions by capacity factor:

| region | generation_mwh | capacity_mw_mean | capacity_factor |
| ------ | -------------- | ---------------- | --------------- |
| 전남     | 3,561,916.61   | 2,960.84         | 14.24%          |
| 전북     | 1,058,199.57   | 889.83           | 14.16%          |
| 울산     | 67,499.26      | 57.24            | 14.12%          |
| 충남     | 1,603,178.97   | 1,353.49         | 13.98%          |
| 부산     | 154,349.48     | 132.14           | 13.87%          |
| 서울     | 20,925.05      | 18.00            | 13.84%          |
| 경북     | 1,011,031.48   | 866.77           | 13.73%          |
| 경남     | 661,741.50     | 582.82           | 13.48%          |
| 경기     | 458,641.14     | 404.43           | 13.42%          |
| 인천     | 66,420.21      | 59.70            | 13.17%          |

## Weather And Generation Relationships

| dataset_id        | target          | feature      | corr_all_rows | corr_generation_positive_rows | non_null_pairs |
| ----------------- | --------------- | ------------ | ------------- | ----------------------------- | -------------- |
| gwangju_ml        | 발전량(Target)     | 일사           | 0.9141        | 0.9141                        | 32,084         |
| gwangju_ml        | 발전량(Target)     | 일사합성4        | 0.9115        | 0.9115                        | 32,084         |
| gwangju_ml        | 발전량(Target)     | 일사합성5        | 0.9115        | 0.9115                        | 32,084         |
| gwangju_ml        | 발전량(Target)     | 일사합성3        | 0.9112        | 0.9112                        | 32,084         |
| gwangju_ml        | 발전량(Target)     | 일사합성6        | 0.9112        | 0.9112                        | 32,084         |
| gwangju_ml        | 발전량(Target)     | 일사합성7        | 0.9109        | 0.9109                        | 32,084         |
| gwangju_ml        | 발전량(Target)     | 일사합성8        | 0.9105        | 0.9105                        | 32,084         |
| gwangju_ml        | 발전량(Target)     | 일사합성9        | 0.9099        | 0.9099                        | 32,084         |
| jeju_status       | 태양광 발전량(MWh)    | 일사량          | 0.8228        | 0.8083                        | 54,113         |
| jeju_status       | 태양광 발전량(MWh)    | 일조(hr)       | 0.7134        | 0.6918                        | 54,113         |
| jeju_status       | 태양광 발전량(MWh)    | 습도           | -0.3257       | -0.3352                       | 54,113         |
| jeju_status       | 태양광 발전량(MWh)    | 전운량(10분위)    | -0.2268       | -0.2508                       | 54,113         |
| jeju_status       | 태양광 발전량(MWh)    | 기온           | 0.1875        | 0.1571                        | 54,113         |
| jeju_status       | 태양광 발전량(MWh)    | 태양광 설비용량(MW) | 0.1843        | 0.1405                        | 54,113         |
| jeju_status       | 태양광 발전량(MWh)    | 강수량(mm)      | -0.0613       | -0.0662                       | 54,113         |
| jeju_status       | 태양광 발전량(MWh)    | 적설(cm)       | -0.0399       | -0.0367                       | 54,113         |
| jeju_training     | 태양광 발전량 합계(MWh) | 이용률          | 0.9590        | 0.9569                        | 52,217         |
| jeju_training     | 태양광 발전량 합계(MWh) | 대기권밖일사량      | 0.7977        | 0.7863                        | 52,216         |
| jeju_training     | 태양광 발전량 합계(MWh) | 지표면일사량       | 0.7807        | 0.7807                        | 28,523         |
| jeju_training     | 태양광 발전량 합계(MWh) | 일조(hr)       | 0.6223        | 0.6223                        | 28,464         |
| jeju_training     | 태양광 발전량 합계(MWh) | 습도           | -0.3382       | -0.3426                       | 52,214         |
| jeju_training     | 태양광 발전량 합계(MWh) | 전운량(3분위)     | -0.2564       | -0.2599                       | 52,175         |
| jeju_training     | 태양광 발전량 합계(MWh) | 전운량(10분위)    | -0.2513       | -0.2545                       | 52,175         |
| jeju_training     | 태양광 발전량 합계(MWh) | 기온           | 0.1920        | 0.1727                        | 52,207         |
| kpx_2025          | 전력거래량(MWh)      | 거래시간         | 0.0561        | -0.0065                       | 166,440        |
| national_training | 발전량(MWh)        | 설비용량(MW)     | 0.5544        | 0.5752                        | 805,881        |
| national_training | 발전량(MWh)        | 대기권밖일사량계산값   | 0.4001        | 0.3545                        | 805,881        |
| national_training | 발전량(MWh)        | 일사량          | 0.3306        | 0.3273                        | 439,684        |
| national_training | 발전량(MWh)        | 일조(hr)       | 0.2568        | 0.2533                        | 439,981        |
| national_training | 발전량(MWh)        | 풍속           | 0.1997        | 0.2015                        | 804,979        |
| national_training | 발전량(MWh)        | 습도           | -0.1633       | -0.1370                       | 805,605        |
| national_training | 발전량(MWh)        | 기온           | 0.1324        | 0.1142                        | 805,709        |
| national_training | 발전량(MWh)        | 적운량(3분위)     | -0.1148       | -0.1243                       | 805,147        |

## Jeju Source Reconciliation

| source_a      | source_b          | overlap_months | first_month | last_month | correlation | exact_match_months | months_abs_pct_diff_gt_1pct | median_abs_pct_diff | mean_abs_pct_diff | max_abs_pct_diff | total_a_mwh  | total_b_mwh  | total_pct_diff |
| ------------- | ----------------- | -------------- | ----------- | ---------- | ----------- | ------------------ | --------------------------- | ------------------- | ----------------- | ---------------- | ------------ | ------------ | -------------- |
| jeju_status   | jeju_training     | 65             | 2019-01     | 2024-05    | 0.776       | 59                 | 5                           | 0.00%               | 5.67%             | 118.06%          | 1,955,940.04 | 2,062,247.51 | -5.29%         |
| jeju_training | national_training | 60             | 2020-01     | 2024-12    | 1.000       | 55                 | 0                           | 0.00%               | 0.01%             | 0.27%            | 2,026,427.40 | 2,026,222.63 | 0.01%          |
| jeju_status   | national_training | 53             | 2020-01     | 2024-05    | 0.721       | 47                 | 5                           | 0.00%               | 6.95%             | 117.99%          | 1,688,402.76 | 1,794,505.47 | -6.09%         |

## Recommended Next Steps

1. Define the canonical target per use case before modeling: site-level Gwangju target, Jeju regional MWh, national regional MWh, and KPX traded MWh are related but not directly interchangeable.
2. Normalize null semantics for rain, snow, sunshine, and radiation. Separate true missing values from zero/no-event values before feature engineering.
3. Add automated tests for UTF-8 readability, unique hourly grain, non-negative generation, positive capacity, humidity/cloud valid ranges, and expected hourly coverage by region/fuel.
4. For model work, use chronological validation splits and group by source/region; do not randomly split hourly rows because seasonality and regional repeated measures are strong.
5. Avoid using `jeju_status` 2024 target rows as-is; either exclude the affected months or backfill only after verifying the data-provider definition against Jeju training/national rows.

## Artifacts

- Tables: `analysis/tables/*.csv`
- Figures: `analysis/figures/*.png`
- Reproducible script: `scripts/analyze_solar_data.py`
