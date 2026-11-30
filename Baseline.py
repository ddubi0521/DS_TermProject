import pathlib

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

# Kaggle 데이터 경로
CANDIDATES = [
    pathlib.Path("/kaggle/input/competitions/name-that-llm"),
    pathlib.Path("/kaggle/input/name-that-llm"),
]

DATA_DIR = next(
    (p for p in CANDIDATES if (p / "train.csv").exists()),
    None,
)

if DATA_DIR is None:
    raise FileNotFoundError(
        "train.csv를 찾을 수 없습니다. "
        "Kaggle Notebook의 Input에 대회 데이터를 추가했는지 확인하세요."
    )

# 데이터 불러오기
train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print(f"Data directory: {DATA_DIR}")
print(
    f"Train shape: {train_df.shape} | "
    f'Unique models: {train_df["model"].nunique()} | '
    f'Prompts: {train_df["prompt_id"].nunique()}'
)
print(f"Test shape: {test_df.shape}")
print(train_df.head(3))

# Word + Character N-Gram TF-IDF + Logistic Regression
model_pipeline = Pipeline(
    [
        (
            "features",
            FeatureUnion(
                [
                    (
                        "word_tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            max_features=25000,
                            sublinear_tf=True,
                        ),
                    ),
                    (
                        "char_tfidf",
                        TfidfVectorizer(
                            analyzer="char",
                            ngram_range=(3, 5),
                            max_features=35000,
                            sublinear_tf=True,
                        ),
                    ),
                ]
            ),
        ),
        ("clf", LogisticRegression(C=2.0, max_iter=1000)),
    ]
)

# 같은 prompt_id가 학습/검증에 나뉘지 않도록 그룹 교차검증
cv_scores = cross_val_score(
    model_pipeline,
    train_df["text"].fillna(""),
    train_df["model"],
    groups=train_df["prompt_id"],
    cv=GroupKFold(n_splits=5),
    scoring="balanced_accuracy",
    n_jobs=-1,
)

print(
    f"5-Fold Grouped CV Balanced Accuracy: "
    f"{cv_scores.mean():.4f} +/- {cv_scores.std():.4f}"
)

# 전체 학습 데이터로 학습
model_pipeline.fit(
    train_df["text"].fillna(""),
    train_df["model"],
)

# 테스트 데이터 예측
test_preds = model_pipeline.predict(
    test_df["text"].fillna("")
)

# 제출 파일 생성
submission = pd.DataFrame(
    {
        "id": test_df["id"],
        "model": test_preds,
    }
)

OUTPUT_PATH = pathlib.Path("/kaggle/working/submission.parquet")
submission.to_parquet(OUTPUT_PATH, index=False)

print(f"Saved {OUTPUT_PATH} with {len(submission)} rows.")
print(submission.head(10))
