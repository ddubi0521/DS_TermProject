# Name That LLM — Experiment Log

짧은 텍스트를 분석하여 해당 텍스트를 생성한 LLM을 18개 모델 중에서 식별하는 다중 분류 프로젝트입니다.

- **Competition:** [Kaggle · Name That LLM](https://www.kaggle.com/competitions/name-that-llm)
- **Metric:** Balanced Accuracy
- **Validation:** 5-Fold GroupKFold (`groups=prompt_id`)
- **Auxiliary Validation:** GroupShuffleSplit (일부 실험)
- **Methods:** TF-IDF, Logistic Regression, Frozen Transformer Embeddings, Fine-tuning, LoRA, Ensemble
- **External Dataset:** [Name That LLM OpenRouter Harvest](https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest)
- **Best OOF Balanced Accuracy:** **0.641 (V70)**
- **Best Public LB:** **0.650 (V70)**

## 📊 실험 결과

버전은 코드 생성 및 실험 기준으로 기록했으며, `Version`은 Kaggle 제출 번호를 의미합니다.

| 날짜 | 제출 | 실험 | 그룹 교차검증 ↑ | Public ↑ |
|---|---|---|---:|---:|
| 2026-10-28 | Version 1 | v1. Baseline: Word + Character TF-IDF + Logistic Regression | 0.3145 ± 0.0153 | 0.322 |
| 2026-10-28 | Version 2 | v2. 문자 TF-IDF 및 규제 강도 튜닝 | 0.3438 ± 0.0119 | 0.324 |
| 2026-10-29 | Version 3 | v3. 문체 통계 22개 추가 | 0.3549 ± 0.0148 | 0.339 |
| 2026-10-29 | Version 5 | v5. 단어 `token_pattern` 변경 | 0.3660 ± 0.0172 | 0.348 |
| 2026-10-29 | Version 6 | v6. 내용 단어 마스킹 TF-IDF 추가 | 0.3823 ± 0.0129 | 0.359 |
| 2026-10-31 | Version 7 | v7. TF-IDF + Style Gaussian LDA 앙상블 | 0.3767 | 0.368 |
| 2026-10-31 | Version 8 | v8. TF-IDF Geometric Ensemble | 0.3890 | 0.364 |
| 2026-10-31 | — | Frozen DeBERTa + PCA(128) + LR | 0.3575 | — |
| 2026-10-31 | Version 9 | v9. Frozen DeBERTa + No PCA + LR (`C=0.03`) | 0.4038 ± 0.0031 | 0.367 |
| 2026-11-01 | — | Character TF-IDF + Frozen DeBERTa Early Fusion (`weight=0.5`) | 0.4153 ± 0.0099 | — |
| 2026-11-01 | Version 10 | v10. Character TF-IDF + Frozen DeBERTa Early Fusion (`weight=1.0`) | 0.4193 ± 0.0177 | 0.394 |
| 2026-11-02 | — | Word + Masked TF-IDF 추가 Multi-View Fusion | 0.4290 ± 0.0148 | — |
| 2026-11-02 | Version 11 | v11. Character + Masked TF-IDF + Frozen DeBERTa (Last Layer) | 0.4323 ± 0.0141 | 0.406 |
| 2026-11-02 | — | DeBERTa Multi-Layer Fusion (`Mid=1.0`, `Last=1.0`) | 0.4434 ± 0.0136 | — |
| 2026-11-02 | Version 12 | v12. DeBERTa Multi-Layer Fusion (`Mid=0.5`, `Last=1.0`) + Character + Masked TF-IDF | 0.4430 ± 0.0168 | 0.415 |
| 2026-11-02 | Version 13 | v13. v12 + ModernBERT-base (Last Layer, `weight=0.5`) | 0.4434 | 0.423 |
| 2026-11-03 | Version 14 | v14. v13 + DeBERTa-v3-large (Last Layer, `weight=0.5`) | 0.4612 | 0.429 |
| 2026-11-03 | Version 15 | v15. v14 + `last_0.70_C_8` | 0.4694 | 0.446 |
| 2026-11-07 | Version 16 | v16. Short Answer Specialist (85단어 이하, 50:50 결합) | 0.4712 | 0.453 |
| 2026-11-08 | Version 17 | v17. v16 (85%) + OOF Probability Stacking (15%) | 0.4753 | 0.454 |
| 2026-11-08 | Version 18 | v18. 85단어 초과 답변에 Contrastive 모델 15% 결합 | 0.4823 | 0.451 |
| 2026-11-17 | Version 19 | v47. OpenRouter Harvest + External Dense Expert (50:50 앙상블) | 0.4901 | 0.471 |
| 2026-11-23 | Version 20 | v55. 기존 앙상블 Blend 90:10 | — | 0.472 |
| 2026-11-24 | Version 24 | v56. Classic + Pool SGD + ModernBERT | — | 0.479 |
| 2026-11-24 | Version 25 | v57. Stage 2 예측 추가 앙상블 | — | 0.478 |
| 2026-11-24 | Version 26 | v58. Stage 3 Multi-Seed ModernBERT 앙상블 | — | 0.481 |
| 2026-11-24 | Version 27 | v59. 추가 Fine-tuning Seed 실험 | — | 0.481 |
| 2026-11-25 | Version 28 | v60. Fast Inference 최적화 | — | 0.478 |
| 2026-11-25 | Version 29 | v63. Focal Loss + Class-Balanced ModernBERT | — | 0.475 |
| 2026-11-28 | Version 30 | v65. 오류 분석 기반 외부 데이터 선별 | — | 0.477 |
| 2026-11-28 | Version 31 | v67. GLM Likelihood Expert 초기 실험 | — | 0.475 |
| 2026-11-28 | Version 32 | v69. Two-Stage LoRA 2개 추가 | — | 0.575 |
| 2026-11-28 | Version 33 | v69. LoRA-only 평가 | — | 0.574 |
| 2026-11-29 | Version 35 | v70. L24 v5 Adapter 세트 3개 추가 | — | 0.650 |
| 2026-11-29 | Version 37 | v70. Adapter Ensemble 검증 및 최적화 | 0.641 (OOF) | 0.650 |

**최종 성능:** Public Balanced Accuracy **0.322 → 0.650**
