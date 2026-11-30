import os
import gc
import re
import random
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from scipy.sparse import hstack, csr_matrix
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder


# 1. Configuration
SEED = 42
N_SPLITS = 5

MAX_LENGTH = 256
BATCH_SIZE = 8

CHAR_C = 12.0
FUSION_WEIGHT = 1.00

# 제출 시간 단축: False
# OOF 0.4193 재현 확인: True
RUN_CV = False

USE_CACHE = True

WORK_DIR = Path("/kaggle/working")
INPUT_DIR = Path("/kaggle/input")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

assert device.type == "cuda", (
    "Kaggle Settings에서 GPU를 활성화하세요."
)

print("GPU:", torch.cuda.get_device_name(0))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(SEED)


# 2. Competition Data Path
DATA_CANDIDATES = [
    INPUT_DIR / "competitions/name-that-llm",
    INPUT_DIR / "name-that-llm",
]

DATA_DIR = next(
    (
        p for p in DATA_CANDIDATES
        if (p / "train.csv").exists()
        and (p / "test.csv").exists()
    ),
    None,
)

if DATA_DIR is None:
    raise FileNotFoundError(
        "Name That LLM 대회 데이터를 Kaggle Input에 추가하세요."
    )

print("Data directory:", DATA_DIR)


# 3. DeBERTa Model Path
def has_model_files(path):

    path = Path(path)

    if not (path / "config.json").exists():
        return False

    has_weights = (
        (path / "model.safetensors").exists()
        or (path / "pytorch_model.bin").exists()
        or (path / "model.safetensors.index.json").exists()
        or (path / "pytorch_model.bin.index.json").exists()
    )

    has_tokenizer = (
        (path / "spm.model").exists()
        or (path / "tokenizer.json").exists()
    )

    return has_weights and has_tokenizer


MODEL_DIR = None

# 1순위: Kaggle Input의 압축 해제된 모델
for config_path in INPUT_DIR.rglob("config.json"):

    candidate = config_path.parent

    if (
        "deberta" in str(candidate).lower()
        and has_model_files(candidate)
    ):
        MODEL_DIR = candidate
        print("Input model found:", MODEL_DIR)
        break


# 2순위: Kaggle Input의 ZIP 모델
if MODEL_DIR is None:

    zip_files = sorted(
        INPUT_DIR.rglob("deberta-v3-base.zip")
    )

    if zip_files:

        zip_path = zip_files[0]

        print("ZIP found:", zip_path)

        extract_dir = (
            WORK_DIR / "deberta-extracted"
        )

        extract_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        with zipfile.ZipFile(zip_path, "r") as z:

            # 압축 해제 전 경로 안전성 확인
            root = extract_dir.resolve()

            for member in z.infolist():

                target = (
                    extract_dir / member.filename
                ).resolve()

                if not target.is_relative_to(root):
                    raise ValueError(
                        "Unsafe ZIP path detected."
                    )

            z.extractall(extract_dir)

        for config_path in extract_dir.rglob(
            "config.json"
        ):

            candidate = config_path.parent

            if has_model_files(candidate):
                MODEL_DIR = candidate
                break


# 3순위: 개발 환경의 모델
if MODEL_DIR is None:

    working_model = (
        WORK_DIR / "deberta-v3-base"
    )

    if has_model_files(working_model):
        MODEL_DIR = working_model


if MODEL_DIR is None:
    raise FileNotFoundError(
        "DeBERTa 모델을 찾지 못했습니다. "
        "Kaggle Input에 모델 ZIP 또는 폴더를 추가하세요."
    )

print("\nModel directory:", MODEL_DIR)


# 4. Load Dataset
train_df = pd.read_csv(
    DATA_DIR / "train.csv"
)

test_df = pd.read_csv(
    DATA_DIR / "test.csv"
)

train_text = (
    train_df["text"]
    .fillna("")
    .astype(str)
    .tolist()
)

test_text = (
    test_df["text"]
    .fillna("")
    .astype(str)
    .tolist()
)

le = LabelEncoder()

y = le.fit_transform(
    train_df["model"].astype(str)
)

groups = train_df["prompt_id"].to_numpy()

K = len(le.classes_)

assert K == 18

print("\nTrain:", train_df.shape)
print("Test:", test_df.shape)
print("Classes:", K)
print("Prompts:", len(np.unique(groups)))


# 5. Dataset
class TextDataset(Dataset):

    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]


# 6. Frozen DeBERTa
tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True,
    use_fast=False,
)

model = AutoModel.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True,
)

model = model.float().to(device)

for param in model.parameters():
    param.requires_grad = False

model.eval()

HIDDEN_SIZE = model.config.hidden_size

print("\nFrozen DeBERTa loaded.")
print("Hidden size:", HIDDEN_SIZE)


# 7. Embedding Extraction
def collate_fn(texts):

    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )


@torch.inference_mode()
def extract_embeddings(texts):

    if len(texts) == 0:
        return np.empty(
            (0, HIDDEN_SIZE),
            dtype=np.float32
        )

    loader = DataLoader(
        TextDataset(texts),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    all_embeddings = []

    for step, batch in enumerate(loader):

        batch = {
            k: v.to(
                device,
                non_blocking=True
            )
            for k, v in batch.items()
        }

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            outputs = model(**batch)

        hidden = outputs.last_hidden_state.float()

        mask = (
            batch["attention_mask"]
            .unsqueeze(-1)
            .to(hidden.dtype)
        )

        # Attention Mask Mean Pooling
        pooled = (
            (hidden * mask).sum(dim=1)
            /
            mask.sum(dim=1).clamp(min=1)
        )

        all_embeddings.append(
            pooled.cpu().numpy()
        )

        if (step + 1) % 50 == 0:

            processed = min(
                (step + 1) * BATCH_SIZE,
                len(texts)
            )

            print(
                f"Processed {processed}/{len(texts)}"
            )

    return np.concatenate(
        all_embeddings,
        axis=0
    ).astype(np.float32)


# 8. Embedding Cache
def get_cache_key(texts, label):

    h = hashlib.sha256()

    h.update(
        str(MODEL_DIR.resolve()).encode()
    )

    h.update(str(MAX_LENGTH).encode())
    h.update(str(HIDDEN_SIZE).encode())
    h.update(label.encode())

    for text in texts:

        b = text.encode("utf-8")

        h.update(
            len(b).to_bytes(8, "little")
        )

        h.update(b)

    return h.hexdigest()[:16]


def load_or_extract(texts, label):

    key = get_cache_key(texts, label)

    path = WORK_DIR / (
        f"fusion_emb_{label}_{key}.npy"
    )

    if USE_CACHE and path.exists():

        cached = np.load(path)

        if (
            cached.shape == (
                len(texts), HIDDEN_SIZE
            )
            and np.isfinite(cached).all()
        ):

            print(
                f"Using cached {label} embeddings."
            )

            return cached

    print(f"\nExtracting {label} embeddings...")

    embeddings = extract_embeddings(texts)

    assert np.isfinite(embeddings).all()

    if USE_CACHE:
        np.save(path, embeddings)

    return embeddings


# 9. Extract Embeddings
X_emb_train = load_or_extract(
    train_text,
    "train"
)

X_emb_test = load_or_extract(
    test_text,
    "test"
)

print("\nEmbedding shapes:")
print("Train:", X_emb_train.shape)
print("Test:", X_emb_test.shape)


# 10. Release GPU Memory
del model

gc.collect()
torch.cuda.empty_cache()

print("\nGPU memory released.")


# 11. Character TF-IDF
def make_char_vectorizer():

    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_features=100000,
        lowercase=False,
        sublinear_tf=True,
        dtype=np.float32,
    )


# 12. Early Fusion Training
def fit_predict_fusion(
    train_idx,
    valid_idx=None,
    weight=1.00,
):

    is_final = valid_idx is None

    train_docs = [
        train_text[i]
        for i in train_idx
    ]

    if is_final:

        valid_docs = test_text
        valid_emb = X_emb_test

    else:

        valid_docs = [
            train_text[i]
            for i in valid_idx
        ]

        valid_emb = X_emb_train[valid_idx]


    # A. Character TF-IDF
    vectorizer = make_char_vectorizer()

    X_char_tr = vectorizer.fit_transform(
        train_docs
    )

    X_char_va = vectorizer.transform(
        valid_docs
    )

    
    # B. DeBERTa Standardization
    scaler = StandardScaler()

    X_dense_tr = scaler.fit_transform(
        X_emb_train[train_idx]
    )

    X_dense_va = scaler.transform(
        valid_emb
    )

    
    # C. L2 Normalization
    X_dense_tr = normalize(
        X_dense_tr,
        norm="l2"
    ).astype(np.float32)

    X_dense_va = normalize(
        X_dense_va,
        norm="l2"
    ).astype(np.float32)

    
    # D. Early Fusion
    X_tr = hstack(
        [
            X_char_tr,
            csr_matrix(
                X_dense_tr * weight
            ),
        ],
        format="csr"
    )

    X_va = hstack(
        [
            X_char_va,
            csr_matrix(
                X_dense_va * weight
            ),
        ],
        format="csr"
    )

    
    # E. Logistic Regression
    clf = LogisticRegression(
        C=CHAR_C,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
    )

    clf.fit(
        X_tr,
        y[train_idx]
    )

    assert np.array_equal(
        clf.classes_,
        np.arange(K)
    )

    probs = clf.predict_proba(
        X_va
    )

    return probs.astype(np.float32)


# 13. Optional 5-Fold CV
if RUN_CV:

    cv = GroupKFold(
        n_splits=N_SPLITS
    )

    oof_probs = np.zeros(
        (len(y), K),
        dtype=np.float32
    )

    fold_scores = []

    print("\n================================")
    print("Early Fusion 1.00 CV")
    print("================================")

    for fold, (tr, va) in enumerate(
        cv.split(
            train_text,
            y,
            groups
        ),
        1
    ):

        probs = fit_predict_fusion(
            tr,
            va,
            weight=FUSION_WEIGHT
        )

        oof_probs[va] = probs

        score = balanced_accuracy_score(
            y[va],
            probs.argmax(axis=1)
        )

        fold_scores.append(score)

        print(
            f"Fold {fold}: BA={score:.4f}"
        )

    oof_score = balanced_accuracy_score(
        y,
        oof_probs.argmax(axis=1)
    )

    print("\n================================")
    print("OOF Evaluation")
    print("================================")

    print(
        f"OOF Balanced Accuracy: {oof_score:.4f}"
    )

    print(
        "Fold scores:",
        np.round(fold_scores, 4)
    )

    np.save(
        WORK_DIR / "early_fusion_100_oof.npy",
        oof_probs
    )

else:

    print(
        "\nCV skipped. "
        "Using previously validated Fusion 1.00."
    )


# 14. Final Training
print("\nTraining final Early Fusion model...")

final_probs = fit_predict_fusion(
    np.arange(len(y)),
    None,
    weight=FUSION_WEIGHT,
)


# 15. Submission
pred_idx = final_probs.argmax(axis=1)

pred_labels = le.inverse_transform(
    pred_idx
)

submission = pd.DataFrame({
    "id": test_df["id"],
    "model": pred_labels
})

assert len(submission) == len(test_df)
assert submission["id"].is_unique
assert submission["model"].isin(le.classes_).all()

OUTPUT = (
    WORK_DIR / "submission.parquet"
)

submission.to_parquet(
    OUTPUT,
    index=False
)

print("\n================================")
print("Submission Complete")
print("================================")

print("Model: Early Fusion 1.00")
print("C:", CHAR_C)
print("Fusion Weight:", FUSION_WEIGHT)
print("Output:", OUTPUT)
print("Shape:", submission.shape)

print("\nPrediction distribution:")
print(submission["model"].value_counts())

print("\nPreview:")
print(submission.head(10))
