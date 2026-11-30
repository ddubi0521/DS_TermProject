# V47 final submission: frozen V46 winner V36_external_dense05_050
# External mass=0.5; probability blend=0.5; no hyperparameter search.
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
MAX_LENGTH = 256
BATCH_SIZE = 8

MASKED_WEIGHT = 0.50
MID_WEIGHT = 0.50
MID_LAYER = -5  # 8th transformer layer (hidden_states[-5])

MODERN_WEIGHT = 0.50
MODERN_BATCH_SIZE = 8
LARGE_WEIGHT = 0.50
LARGE_BATCH_SIZE = 4  # Lower memory consumption on Kaggle T4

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
    "Kaggle Settings에서 GPU를 활성화하세요 (frozen embedding extraction)."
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


def is_deberta_base(path):
    import json
    try:
        cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        return (cfg.get("hidden_size") == 768 and cfg.get("num_hidden_layers") == 12
                and cfg.get("model_type") in ("deberta-v2", "deberta"))
    except (OSError, ValueError):
        return False


MODEL_DIR = None

# 1순위: Kaggle Input의 압축 해제된 모델
for config_path in INPUT_DIR.rglob("config.json"):

    candidate = config_path.parent

    if (
        "deberta" in str(candidate).lower()
        and has_model_files(candidate)
        and is_deberta_base(candidate)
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

            if has_model_files(candidate) and is_deberta_base(candidate):
                MODEL_DIR = candidate
                break


# 3순위: 개발 환경의 모델
if MODEL_DIR is None:

    working_model = (
        WORK_DIR / "deberta-v3-base"
    )

    if has_model_files(working_model) and is_deberta_base(working_model):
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

train_text = (
    train_df["text"]
    .fillna("")
    .astype(str)
    .tolist()
)

test_df = pd.read_csv(DATA_DIR / "test.csv")
test_text = test_df["text"].fillna("").astype(str).tolist()
assert len(test_df) > 0 and test_df["id"].is_unique

le = LabelEncoder()

y = le.fit_transform(
    train_df["model"].astype(str)
)

groups = train_df["prompt_id"].to_numpy()

K = len(le.classes_)

assert K == 18

print("\nTrain:", train_df.shape)
print("Classes:", K)
print("Prompts:", len(np.unique(groups)))


OUT_DIR = WORK_DIR / 'v47_external_dense05_050_submission'
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXTERNAL_FILES = ['/kaggle/input/datasets/willrice/name-that-llm-openrouter-harvest/passages.csv']
EXTERNAL_SLUGS = ('name-that-llm-openrouter-harvest',)
MAX_EXTERNAL_PER_CLASS = 1500
EXTERNAL_MASS = 0.5  # selected V46 mass; external/official mass ratio for covered classes
EXTERNAL_SEEDS = (18101, 18102, 18103)
CANDIDATES = ('V36', 'official_sparse', 'external_sparse', 'V36_official_025', 'V36_external_025', 'V36_external_050')


def text_key(s):
    return ' '.join(str(s).split()).casefold()


def load_external():
    # Will Rice, Name That LLM OpenRouter Harvest.
    # https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest
    path = Path(EXTERNAL_FILES[0])
    if not path.is_file():
        matches = sorted(p for p in INPUT_DIR.rglob('passages.csv')
                         if EXTERNAL_SLUGS[0] in str(p).lower())
        if len(matches) != 1:
            raise FileNotFoundError('Attach OpenRouter Harvest passages.csv; set EXTERNAL_FILES if needed.')
        path = matches[0]
    df = pd.read_csv(path)
    required = {'text', 'label'}
    if not required.issubset(df.columns):
        raise ValueError(f'Expected text and label; found {df.columns.tolist()}')
    print('Harvest source:', path, 'raw rows:', len(df), flush=True)
    z = df.dropna(subset=['text', 'label']).copy()
    z['model'] = z.label.astype(str).str.strip()
    z['text'] = z.text.astype(str)
    print('Unmatched labels:', sorted(set(z.model) - set(le.classes_)), flush=True)
    z = z[z.model.isin(le.classes_)].copy()
    if 'finish_reason' in z:
        z = z[z.finish_reason.astype(str).str.lower().eq('stop')].copy()
    if {'requested_model', 'served_model'}.issubset(z.columns):
        # Conservative: do not trust a response served by a different model ID.
        valid = (z.requested_model.astype(str).str.strip().str.lower() ==
                 z.served_model.astype(str).str.strip().str.lower())
        print('Requested/served mismatch removed:', int((~valid).sum()), flush=True)
        z = z[valid].copy()
    z['key'] = z.text.map(text_key)
    official = set(map(text_key, train_text))
    z = z[~z.key.isin(official) & z.text.str.split().str.len().between(30, 300)]
    z = z[z.groupby('key').model.transform('nunique') == 1].drop_duplicates('key')
    z = pd.concat([part.sample(n=min(len(part), MAX_EXTERNAL_PER_CLASS), random_state=42)
                   for _, part in z.groupby('model')], ignore_index=True) if len(z) else z
    # Additional submission safeguard: do not train on exact test-text overlaps.
    overlap = z.key.isin(set(map(text_key, test_text)))
    print('Exact test-text overlaps removed:', int(overlap.sum()), flush=True)
    z = z[~overlap].copy()
    if not len(z):
        raise ValueError('No usable external rows after filtering.')
    counts = z.model.value_counts().reindex(le.classes_, fill_value=0)
    print('External retained:', len(z), 'covered classes:', int((counts > 0).sum()), '/', K, flush=True)
    print('External class counts:\n', counts.to_string(), flush=True)
    counts.rename('count').to_csv(OUT_DIR/'external_counts.csv')
    return z.text.tolist(), le.transform(z.model)


EXTERNAL = load_external()
EXT_TEXT, EXT_Y = EXTERNAL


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
    """Return (layer8_mean, layer12_mean); same FP16 inference as baseline."""
    if len(texts) == 0:
        empty = np.empty((0, HIDDEN_SIZE), dtype=np.float32)
        return empty, empty.copy()

    loader = DataLoader(
        TextDataset(texts), batch_size=BATCH_SIZE,
        shuffle=False, collate_fn=collate_fn,
        num_workers=0, pin_memory=True,
    )
    mid_list, last_list = [], []
    for step, batch in enumerate(loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(**batch, output_hidden_states=True)
        mask = batch["attention_mask"].unsqueeze(-1).float()

        def pool(hidden):
            hidden = hidden.float()
            return ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).cpu().numpy()

        mid_list.append(pool(outputs.hidden_states[MID_LAYER]))
        last_list.append(pool(outputs.hidden_states[-1]))
        if (step + 1) % 50 == 0:
            print(f"Processed {min((step + 1) * BATCH_SIZE, len(texts))}/{len(texts)}")

    return (np.concatenate(mid_list).astype(np.float32),
            np.concatenate(last_list).astype(np.float32))


# 8. Cached two-layer features (train/test separately)
def get_cache_key(texts, label):
    h = hashlib.sha256()
    h.update(str(MODEL_DIR.resolve()).encode())
    h.update(f"mid={MID_LAYER}|last=-1|length={MAX_LENGTH}|dim={HIDDEN_SIZE}|{label}".encode())
    for text in texts:
        b = text.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()[:16]


def load_or_extract(texts, label):
    key = get_cache_key(texts, label)
    mid_path = WORK_DIR / f"multilayer_{label}_mid_{key}.npy"
    last_path = WORK_DIR / f"multilayer_{label}_last_{key}.npy"
    if USE_CACHE and mid_path.exists() and last_path.exists():
        mid, last = np.load(mid_path), np.load(last_path)
        shape = (len(texts), HIDDEN_SIZE)
        if mid.shape == shape and last.shape == shape and np.isfinite(mid).all() and np.isfinite(last).all():
            print(f"Using {label} two-layer cache")
            return mid, last
    print(f"Extracting {label} 8th + 12th layer embeddings...")
    mid, last = extract_embeddings(texts)
    assert np.isfinite(mid).all() and np.isfinite(last).all()
    if USE_CACHE:
        np.save(mid_path, mid)
        np.save(last_path, last)
    return mid, last


# 9. Extract train and (hidden) test layers
X_mid_train, X_emb_train = load_or_extract(train_text, "train")
X_mid_ext, X_emb_ext = load_or_extract(EXT_TEXT, "harvest_v46")
X_mid_test, X_emb_test = load_or_extract(test_text, "test")
print("Train last/mid:", X_emb_train.shape, X_mid_train.shape)
print("Test last/mid:", X_emb_test.shape, X_mid_test.shape)


# 10. Release GPU Memory
del model

gc.collect()
torch.cuda.empty_cache()

print("\nGPU memory released.")


# 10A. ModernBERT model path (Kaggle Input folder / ZIP)
import transformers
from packaging.version import Version
print("Transformers version:", transformers.__version__)
if Version(transformers.__version__.split("+")[0]) < Version("4.48.0"):
    raise RuntimeError(
        "ModernBERT requires transformers >= 4.48.0. "
        "Update Kaggle environment with a compatible version before running."
    )


def modern_model_ready(path):
    path = Path(path)
    if not (path / "config.json").exists():
        return False
    has_weights = any((path / name).exists() for name in (
        "model.safetensors", "pytorch_model.bin",
        "model.safetensors.index.json", "pytorch_model.bin.index.json"
    ))
    has_tokenizer = any((path / name).exists() for name in (
        "tokenizer.json", "vocab.txt", "tokenizer_config.json"
    ))
    if not (has_weights and has_tokenizer):
        return False
    import json
    try:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return cfg.get("model_type") == "modernbert" and cfg.get("hidden_size") == 768 and cfg.get("num_hidden_layers") == 22
    except Exception:
        return False


MODERN_DIR = None
for config_path in INPUT_DIR.rglob("config.json"):
    if modern_model_ready(config_path.parent):
        MODERN_DIR = config_path.parent
        break

if MODERN_DIR is None:
    modern_zips = sorted(
        p for p in INPUT_DIR.rglob("*.zip")
        if "modernbert" in p.name.lower()
    )
    for zip_path in modern_zips:
        extract_dir = WORK_DIR / "modernbert-extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            root = extract_dir.resolve()
            for member in z.infolist():
                target = (extract_dir / member.filename).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("Unsafe ModernBERT ZIP path")
            z.extractall(extract_dir)
        for config_path in extract_dir.rglob("config.json"):
            if modern_model_ready(config_path.parent):
                MODERN_DIR = config_path.parent
                break
        if MODERN_DIR is not None:
            break

if MODERN_DIR is None:
    for config_path in WORK_DIR.rglob("config.json"):
        if modern_model_ready(config_path.parent):
            MODERN_DIR = config_path.parent
            break

if MODERN_DIR is None:
    raise FileNotFoundError(
        "ModernBERT-base 모델이 없습니다. "
        "Hugging Face answerdotai/ModernBERT-base의 전체 모델 파일을 "
        "Kaggle Input에 폴더 또는 ModernBERT 이름의 ZIP으로 추가하세요."
    )

print("ModernBERT directory:", MODERN_DIR)


# 10B. Frozen ModernBERT last-hidden-state mean embeddings
modern_tokenizer = AutoTokenizer.from_pretrained(
    str(MODERN_DIR), local_files_only=True, use_fast=True
)
# SDPA avoids requiring flash-attn installation on Kaggle T4.
modern_encoder = AutoModel.from_pretrained(
    str(MODERN_DIR), local_files_only=True, attn_implementation="sdpa"
).float().to(device).eval()
for p in modern_encoder.parameters():
    p.requires_grad = False

MODERN_HIDDEN = int(modern_encoder.config.hidden_size)
print("ModernBERT hidden size:", MODERN_HIDDEN)


def modern_collate_fn(texts):
    return modern_tokenizer(
        texts, padding=True, truncation=True,
        max_length=MAX_LENGTH, return_tensors="pt"
    )


@torch.inference_mode()
def extract_modern_embeddings(texts):
    if not texts:
        return np.zeros((0, MODERN_HIDDEN), dtype=np.float32)
    loader = DataLoader(
        TextDataset(texts), batch_size=MODERN_BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True,
        collate_fn=modern_collate_fn
    )
    all_features = []
    for step, batch in enumerate(loader, 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = modern_encoder(**batch)
        hidden = out.last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        all_features.append(pooled.cpu().numpy().astype(np.float32))
        if step % 50 == 0:
            print("ModernBERT processed:", min(step * MODERN_BATCH_SIZE, len(texts)), "/", len(texts))
    return np.concatenate(all_features)


def get_modern_cache(texts, name):
    h = hashlib.sha256()
    h.update(str(MODERN_DIR.resolve()).encode())
    h.update(f"modernbert-last-mean-v1-length={MAX_LENGTH}-name={name}".encode())
    for s in texts:
        b = s.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    path = WORK_DIR / f"modernbert_{name}_{h.hexdigest()[:16]}.npy"
    if USE_CACHE and path.exists():
        x = np.load(path)
        if x.shape == (len(texts), MODERN_HIDDEN) and np.isfinite(x).all():
            print("ModernBERT cache loaded:", name)
            return x
    print("Extracting ModernBERT:", name)
    x = extract_modern_embeddings(texts)
    assert x.shape == (len(texts), MODERN_HIDDEN) and np.isfinite(x).all()
    if USE_CACHE:
        np.save(path, x)
    return x


X_modern_train = get_modern_cache(train_text, "train")
X_modern_ext = get_modern_cache(EXT_TEXT, "harvest_v46")
X_modern_test = get_modern_cache(test_text, "test")
print("ModernBERT train:", X_modern_train.shape)
del modern_encoder
gc.collect()
torch.cuda.empty_cache()


# 10C. DeBERTa-v3-large (24 layers, 1024 hidden)
import json


def is_deberta_large(path):
    path = Path(path)
    if not has_model_files(path):
        return False
    try:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return (cfg.get("hidden_size") == 1024
                and cfg.get("num_hidden_layers") == 24
                and cfg.get("model_type") == "deberta-v2")
    except (OSError, ValueError):
        return False


def safe_extract_zip(zip_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as z:
        for member in z.infolist():
            target = (output_dir / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError("Unsafe ZIP path: " + member.filename)
        z.extractall(output_dir)


LARGE_DIR = None
for config_path in INPUT_DIR.rglob("config.json"):
    if is_deberta_large(config_path.parent):
        LARGE_DIR = config_path.parent
        break

if LARGE_DIR is None:
    large_zips = sorted(
        p for p in INPUT_DIR.rglob("*.zip")
        if "deberta" in p.name.lower() and "large" in p.name.lower()
    )
    for zip_path in large_zips:
        target = WORK_DIR / "deberta-v3-large-extracted"
        safe_extract_zip(zip_path, target)
        for config_path in target.rglob("config.json"):
            if is_deberta_large(config_path.parent):
                LARGE_DIR = config_path.parent
                break
        if LARGE_DIR is not None:
            break

if LARGE_DIR is None:
    for config_path in WORK_DIR.rglob("config.json"):
        if is_deberta_large(config_path.parent):
            LARGE_DIR = config_path.parent
            break

if LARGE_DIR is None:
    raise FileNotFoundError(
        "DeBERTa-v3-large model not found. Download all files from "
        "https://huggingface.co/microsoft/deberta-v3-large and add the model "
        "folder or a ZIP named deberta-v3-large.zip to Kaggle Input. "
        "Keep the existing DeBERTa-v3-base and ModernBERT datasets too."
    )

print("DeBERTa-v3-large directory:", LARGE_DIR)

large_tokenizer = AutoTokenizer.from_pretrained(
    str(LARGE_DIR), local_files_only=True, use_fast=False
)

large_encoder = AutoModel.from_pretrained(
    str(LARGE_DIR), local_files_only=True
).float().to(device).eval()
for p in large_encoder.parameters():
    p.requires_grad = False

LARGE_HIDDEN = int(large_encoder.config.hidden_size)
assert LARGE_HIDDEN == 1024


def large_collate_fn(texts):
    return large_tokenizer(
        texts, padding=True, truncation=True,
        max_length=MAX_LENGTH, return_tensors="pt"
    )


@torch.inference_mode()
def extract_large_embeddings(texts):
    if not texts:
        return np.empty((0, LARGE_HIDDEN), dtype=np.float32)
    loader = DataLoader(
        TextDataset(texts), batch_size=LARGE_BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True,
        collate_fn=large_collate_fn
    )
    features = []
    for step, batch in enumerate(loader, 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = large_encoder(**batch)
        hidden = outputs.last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        features.append(pooled.cpu().numpy().astype(np.float32))
        if step % 100 == 0:
            print("Large extracted:", min(step * LARGE_BATCH_SIZE, len(texts)), "/", len(texts))
    return np.concatenate(features, axis=0)


def get_large_cache(texts, label):
    h = hashlib.sha256()
    h.update(str(LARGE_DIR.resolve()).encode("utf-8"))
    h.update(f"deberta-v3-large-lastmean-v1|len={MAX_LENGTH}|{label}".encode())
    for value in texts:
        b = value.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    path = WORK_DIR / f"deberta_large_{label}_{h.hexdigest()[:16]}.npy"
    if USE_CACHE and path.exists():
        x = np.load(path)
        if x.shape == (len(texts), LARGE_HIDDEN) and np.isfinite(x).all():
            print("Loaded DeBERTa-large cache:", label)
            return x
    print("Extracting DeBERTa-v3-large:", label)
    x = extract_large_embeddings(texts)
    assert x.shape == (len(texts), LARGE_HIDDEN) and np.isfinite(x).all()
    if USE_CACHE:
        np.save(path, x)
    return x


X_large_train = get_large_cache(train_text, "train")
X_large_ext = get_large_cache(EXT_TEXT, "harvest_v46")
X_large_test = get_large_cache(test_text, "test")
print("Large train:", X_large_train.shape)

del large_encoder
gc.collect()
torch.cuda.empty_cache()


# V35: OOF stacking on <=85-word responses, with strict nested groups
from sklearn.model_selection import GroupShuffleSplit
from sklearn.exceptions import ConvergenceWarning
import time
import warnings

OUT_DIR = WORK_DIR / "v47_external_dense05_050_submission"
OUT_DIR.mkdir(exist_ok=True, parents=True)
FEATURE_WEIGHTS = {
    "char": 1.00, "masked": 0.50,
    "deberta_last": 0.70, "deberta_mid": 0.50,
    "modern": 0.50, "large": 0.50,
}
FEATURE_ORDER = tuple(FEATURE_WEIGHTS)
BASELINE_C = 8.0
SPECIALIST_TRAIN_MAX_WORDS = 120
STYLE_WEIGHT = 0.75
BLEND_MAX_WORDS = 85
BLEND_WEIGHT = 0.50

INNER_SPLITS = 3
META_C = 0.10
META_WEIGHTS = (0.15, 0.30)
EXTRA_SEEDS = (13101, 13102, 13103)
EXTRA_TEST_SIZE = 0.25
CANDIDATES = ("V17_baseline", "V29_champion", "V35_stack015", "V35_stack030")

# The code below uses the unchanged V17/V29 feature definitions from V33.

KEEP_WORDS = frozenset("""
a an the i we you he she it they me us him her them
my our your his its their mine ours yours hers theirs
this that these those and or but because although if while
of in on at to for from with by about into over under between through
is are was were be been being have has had do does did
can could may might must should would will not no as than so also
however therefore then yet though since until unless whereas
there here which who whom whose what when where why how
all any each every some many few more most much such only just
""".split())
TOKEN_RE = re.compile(r"(?u)\b\w+\b|[^\w\s]")


def mask_content_words(text):
    result = []
    for token in TOKEN_RE.findall(text):
        lower = token.lower()
        if lower in KEEP_WORDS:
            result.append(lower)
        elif token.isdecimal():
            result.append("NUM")
        elif re.fullmatch(r"\w+", token):
            result.append("WORD")
        else:
            result.append(token)
    return " ".join(result)


def make_vectorizer(kind):
    if kind == "char":
        return TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=2,
            max_features=100000, lowercase=False,
            sublinear_tf=True, dtype=np.float32,
        )
    if kind == "masked":
        return TfidfVectorizer(
            tokenizer=str.split, token_pattern=None,
            lowercase=False, ngram_range=(2, 4),
            min_df=2, max_features=30000,
            sublinear_tf=True, dtype=np.float32,
        )
    raise ValueError(kind)


def style_features(text):
    """Content-light stylistic measurements. Computed per row, no fitted state."""
    s = text or ""
    words = s.split()
    n_words = max(len(words), 1)
    n_chars = max(len(s), 1)
    lines = s.splitlines() or [s]
    nonempty = [ln.strip() for ln in lines if ln.strip()]
    word_lengths = np.array([len(w) for w in words], dtype=np.float32)
    alpha = max(sum(ch.isalpha() for ch in s), 1)
    lower = s.lower()
    count = lambda ch: s.count(ch)
    sentence_marks = count(".") + count("!") + count("?")
    bullet_lines = sum(bool(re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", ln)) for ln in lines)
    heading_lines = sum(ln.lstrip().startswith("#") for ln in lines)
    features = [
        np.log1p(len(words)), np.log1p(len(s)),
        float(np.mean(word_lengths)) if len(word_lengths) else 0.0,
        float(np.std(word_lengths)) if len(word_lengths) else 0.0,
        len(s) / n_words, n_words / max(sentence_marks, 1),
        len(lines) / n_words, len(nonempty) / n_words,
        sum(ch.isupper() for ch in s) / alpha,
        sum(ch.isdigit() for ch in s) / n_chars,
        sum(ch.isspace() for ch in s) / n_chars,
        count(",") / n_words, count(".") / n_words,
        count(":") / n_words, count(";") / n_words,
        count("!") / n_words, count("?") / n_words,
        (count("(") + count(")")) / n_words,
        (count('"') + count("'")) / n_words,
        (count("-") + count("—") + count("–")) / n_words,
        count("*") / n_words, count("`") / n_words,
        count("#") / n_words, count("\n") / n_words,
        bullet_lines / max(len(lines), 1),
        heading_lines / max(len(lines), 1),
        count("\n\n") / max(len(lines), 1),
        sum(ch in "[]{}" for ch in s) / n_words,
        sum(ch in "😊🙂😀😅😂✨👍" for ch in s) / n_words,
        sum(lower.count(t) for t in ("however", "therefore", "moreover", "overall")) / n_words,
        sum(lower.count(t) for t in ("firstly", "secondly", "finally", "in summary")) / n_words,
        sum(lower.count(t) for t in ("i'm sorry", "as an ai", "i can't", "i cannot")) / n_words,
        sum(lower.count(t) for t in ("certainly", "sure", "of course", "let me")) / n_words,
    ]
    return np.asarray(features, dtype=np.float32)


TRAIN_MASKED = [mask_content_words(s) for s in train_text]
WORD_COUNTS = np.array([len(s.split()) for s in train_text], dtype=np.int32)
STYLE_MATRIX = np.vstack([style_features(s) for s in train_text])
DENSE_TRAIN = {
    "deberta_last": X_emb_train,
    "deberta_mid": X_mid_train,
    "modern": X_modern_train,
    "large": X_large_train,
}

TEST_MASKED = [mask_content_words(t) for t in test_text]
TEST_WORD_COUNTS = np.array([len(t.split()) for t in test_text], dtype=np.int32)
TEST_STYLE_MATRIX = np.vstack([style_features(t) for t in test_text])
DENSE_TEST = {"deberta_last": X_emb_test, "deberta_mid": X_mid_test,
              "modern": X_modern_test, "large": X_large_test}
assert all(a.shape[0] == len(test_df) and np.isfinite(a).all() for a in DENSE_TEST.values())

assert K == 18 and len(y) == len(train_text) == len(groups)
assert np.isfinite(STYLE_MATRIX).all()
assert all(a.shape[0] == len(y) for a in DENSE_TRAIN.values())


def make_split_features(tr_idx, va_idx):
    """V17 feature preprocessing: train-only fit, no prompt leakage."""
    tr_idx, va_idx = np.asarray(tr_idx), np.asarray(va_idx)
    if set(groups[tr_idx]) & set(groups[va_idx]):
        raise AssertionError("Prompt leakage detected")
    tr_views, va_views = {}, {}
    for name, docs in (("char", train_text), ("masked", TRAIN_MASKED)):
        vec = make_vectorizer(name)
        tr_views[name] = vec.fit_transform([docs[i] for i in tr_idx]).tocsr()
        va_views[name] = vec.transform([docs[i] for i in va_idx]).tocsr()
    for name, values in DENSE_TRAIN.items():
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(values[tr_idx])
        x_va = scaler.transform(values[va_idx])
        tr_views[name] = csr_matrix(normalize(x_tr, norm="l2").astype(np.float32))
        va_views[name] = csr_matrix(normalize(x_va, norm="l2").astype(np.float32))
    x_tr = hstack(
        [tr_views[name] * np.float32(FEATURE_WEIGHTS[name]) for name in FEATURE_ORDER],
        format="csr", dtype=np.float32,
    )
    x_va = hstack(
        [va_views[name] * np.float32(FEATURE_WEIGHTS[name]) for name in FEATURE_ORDER],
        format="csr", dtype=np.float32,
    )
    return x_tr, x_va


def make_style_features(tr_idx, va_idx, short_local):
    """Style scaler fitted on SHORT TRAIN ONLY, never validation."""
    scaler = StandardScaler()
    tr_style = scaler.fit_transform(STYLE_MATRIX[tr_idx[short_local]])
    va_style = scaler.transform(STYLE_MATRIX[va_idx])
    # Avoid a single extreme count dominating a low-data specialist.
    tr_style = normalize(np.clip(tr_style, -5, 5), norm="l2")
    va_style = normalize(np.clip(va_style, -5, 5), norm="l2")
    return (csr_matrix(np.asarray(tr_style, dtype=np.float32) * STYLE_WEIGHT),
            csr_matrix(np.asarray(va_style, dtype=np.float32) * STYLE_WEIGHT))


def make_lr():
    return LogisticRegression(
        C=BASELINE_C, class_weight="balanced",
        solver="lbfgs", max_iter=1000,
    )


def safe_predict_proba(model, x, n_classes=K):
    p = model.predict_proba(x)
    if not np.array_equal(model.classes_, np.arange(n_classes)):
        raise ValueError("Model is missing classes; cannot blend probabilities")
    if p.shape[1] != n_classes or not np.isfinite(p).all():
        raise ValueError("Invalid probability matrix")
    return p




def fit_with_warning(model, x, labels, sample_weight=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, labels, sample_weight=sample_weight)
    if any(issubclass(z.category, ConvergenceWarning) for z in caught):
        print("[WARN] LogisticRegression convergence warning", flush=True)
    return model


# V35 nested OOF stacking implementation
def make_meta_features(p_base, p_special, counts):
    """Only out-of-sample base probabilities may be used to TRAIN the meta model.

    Input is 18 log-probabilities for each base head, their log-ratios,
    and one simple word-count feature. No true labels or prompt IDs are used.
    """
    eps = 1e-6
    pb = np.clip(np.asarray(p_base, dtype=np.float64), eps, 1)
    ps = np.clip(np.asarray(p_special, dtype=np.float64), eps, 1)
    if pb.shape != ps.shape or pb.ndim != 2 or pb.shape[1] != K:
        raise ValueError("Invalid probability shapes")
    lb = np.log(pb)
    ls = np.log(ps)
    # Center logs per row: contains within-model relative evidence.
    lb = lb - lb.mean(axis=1, keepdims=True)
    ls = ls - ls.mean(axis=1, keepdims=True)
    # Reasonable fixed scaling, NOT learned from evaluation data.
    words = (np.log1p(np.asarray(counts, dtype=np.float64)) / np.log(121)).reshape(-1, 1)
    x = np.concatenate([lb, ls, lb-ls, words], axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Invalid stacker input")
    return x.astype(np.float32)


def inner_oof_base_probabilities(tr_idx):
    """Compute training features for meta learner with STRICT prompt-disjoint folds.

    Nested structure: outer train -> inner OOF for meta training -> outer valid.
    No predictions made by a model on its own fitted rows enter meta training.
    """
    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    n = len(tr_idx)
    oof_base = np.full((n, K), np.nan, dtype=np.float64)
    oof_spec = np.full((n, K), np.nan, dtype=np.float64)
    inner_cv = GroupKFold(n_splits=INNER_SPLITS)
    for fold, (a, b) in enumerate(inner_cv.split(
            np.zeros(n), y[tr_idx], groups[tr_idx]), 1):
        ia, ib = tr_idx[a], tr_idx[b]
        print(f"    Inner OOF {fold}/{INNER_SPLITS}: train={len(ia)}, valid={len(ib)}", flush=True)
        x_a, x_b = make_split_features(ia, ib)
        base = fit_with_warning(make_lr(), x_a, y[ia])
        oof_base[b] = safe_predict_proba(base, x_b)

        short = WORD_COUNTS[ia] <= SPECIALIST_TRAIN_MAX_WORDS
        if np.unique(y[ia][short]).size != K:
            raise ValueError("Not all 18 classes present in inner short training")
        style_a, style_b = make_style_features(ia, ib, short)
        xs_a = hstack([x_a[short], style_a], format="csr", dtype=np.float32)
        xs_b = hstack([x_b, style_b], format="csr", dtype=np.float32)
        spec = fit_with_warning(make_lr(), xs_a, y[ia][short])
        oof_spec[b] = safe_predict_proba(spec, xs_b)
        del x_a, x_b, xs_a, xs_b, style_a, style_b, base, spec
        gc.collect()
    if not (np.isfinite(oof_base).all() and np.isfinite(oof_spec).all()):
        raise RuntimeError("Meta training OOF probabilities incomplete")
    return oof_base, oof_spec


def meta_fit(tr_idx, p_base_oof, p_spec_oof):
    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    short = WORD_COUNTS[tr_idx] <= BLEND_MAX_WORDS
    if np.unique(y[tr_idx][short]).size != K:
        raise ValueError("Not all 18 classes present in short meta training")
    meta_x = make_meta_features(
        p_base_oof[short], p_spec_oof[short], WORD_COUNTS[tr_idx][short]
    )
    # Small, heavily regularized model. Balanced weights to match BA objective.
    model = LogisticRegression(
        C=META_C, class_weight="balanced", solver="lbfgs", max_iter=800,
    )
    fit_with_warning(model, meta_x, y[tr_idx][short])
    if not np.array_equal(model.classes_, np.arange(K)):
        raise ValueError("Meta classifier is missing a class")
    return model


def sparse_expert(tr_idx, va_idx=None, external=None, dense=False, mass=EXTERNAL_MASS):
    docs = [train_text[i] for i in tr_idx]
    labs = y[tr_idx].copy()
    n_off = len(docs)
    if external is not None:
        ext_docs, ext_y = external
        docs += ext_docs
        labs = np.concatenate([labs, ext_y])
    weights = np.ones(len(labs), dtype=np.float64)
    for c in range(K):
        official_mask = labs[:n_off] == c
        n = int(official_mask.sum())
        if not n: raise ValueError('Missing official class')
        ext_mask = labs[n_off:] == c
        m = int(ext_mask.sum())
        # Equal total mass per class; cap external influence, preserve all labels.
        weights[:n_off][official_mask] = 1 / (n * (1 + mass if m else 1))
        if m: weights[n_off:][ext_mask] = mass / (m * (1 + mass))
    weights *= len(labs) / weights.sum()
    valid = test_text if va_idx is None else [train_text[i] for i in va_idx]
    blocks_tr, blocks_va = [], []
    for kind, weight in [('char', 1.), ('masked', .5), ('word', .5)]:
        vec = (TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=60000,
                              token_pattern=r'(?u)\b\w+\b|[^\w\s]', lowercase=False,
                              sublinear_tf=True, dtype=np.float32) if kind == 'word' else make_vectorizer(kind))
        a = [mask_content_words(t) for t in docs] if kind == 'masked' else docs
        b = [mask_content_words(t) for t in valid] if kind == 'masked' else valid
        blocks_tr.append(vec.fit_transform(a) * weight)
        blocks_va.append(vec.transform(b) * weight)
    scaler = StandardScaler()
    a = scaler.fit_transform(np.vstack([style_features(t) for t in docs]))
    b = scaler.transform(np.vstack([style_features(t) for t in valid]))
    blocks_tr.append(csr_matrix(normalize(np.clip(a,-5,5))*0.5))
    blocks_va.append(csr_matrix(normalize(np.clip(b,-5,5))*0.5))
    if dense:
        external_views = {"deberta_last": X_emb_ext, "deberta_mid": X_mid_ext,
                          "modern": X_modern_ext, "large": X_large_ext}
        for name, values in DENSE_TRAIN.items():
            train_values = values[tr_idx]
            if external is not None:
                train_values = np.concatenate([train_values, external_views[name]], axis=0)
            # Fit scaling only on official training fold; avoid external domain shift.
            scaler = StandardScaler().fit(values[tr_idx])
            weight = FEATURE_WEIGHTS[name]
            blocks_tr.append(csr_matrix(normalize(scaler.transform(train_values)).astype(np.float32) * weight))
            blocks_va.append(csr_matrix(normalize(scaler.transform(DENSE_TEST[name] if va_idx is None else values[va_idx])).astype(np.float32) * weight))
    a = hstack(blocks_tr, format='csr', dtype=np.float32)
    b = hstack(blocks_va, format='csr', dtype=np.float32)
    # Keep the regularization reference tied to official training size.
    weights *= n_off / weights.sum()
    clf = LogisticRegression(C=8, solver='lbfgs', max_iter=1000)
    fit_with_warning(clf, a, labs, sample_weight=weights)
    return safe_predict_proba(clf,b)


def make_full_train_test_features():
    """V35 feature pipeline fitted on ALL labeled train, applied to test."""
    tr_views, te_views = {}, {}
    for name, tr_docs, te_docs in (
        ("char", train_text, test_text),
        ("masked", TRAIN_MASKED, TEST_MASKED),
    ):
        print("Fitting final", name, "TF-IDF...", flush=True)
        vec = make_vectorizer(name)
        tr_views[name] = vec.fit_transform(tr_docs).tocsr()
        te_views[name] = vec.transform(te_docs).tocsr()
    for name, data_tr in DENSE_TRAIN.items():
        print("Fitting final", name, "scaler...", flush=True)
        scaler = StandardScaler()
        tr_scaled = scaler.fit_transform(data_tr)
        te_scaled = scaler.transform(DENSE_TEST[name])
        tr_views[name] = csr_matrix(normalize(tr_scaled, norm="l2").astype(np.float32))
        te_views[name] = csr_matrix(normalize(te_scaled, norm="l2").astype(np.float32))
    x_train = hstack(
        [tr_views[name] * np.float32(FEATURE_WEIGHTS[name]) for name in FEATURE_ORDER],
        format="csr", dtype=np.float32,
    )
    x_test = hstack(
        [te_views[name] * np.float32(FEATURE_WEIGHTS[name]) for name in FEATURE_ORDER],
        format="csr", dtype=np.float32,
    )
    assert x_train.shape[0] == len(train_df)
    assert x_test.shape[0] == len(test_df)
    assert x_train.shape[1] == x_test.shape[1]
    return x_train, x_test

def make_full_style_features(short_train_mask):
    """Fit style scaler on <=120-word training rows only, matching V35."""
    scaler = StandardScaler()
    tr_style = scaler.fit_transform(STYLE_MATRIX[short_train_mask])
    te_style = scaler.transform(TEST_STYLE_MATRIX)
    tr_style = normalize(np.clip(tr_style, -5, 5), norm="l2")
    te_style = normalize(np.clip(te_style, -5, 5), norm="l2")
    return (
        csr_matrix(np.asarray(tr_style, dtype=np.float32) * STYLE_WEIGHT),
        csr_matrix(np.asarray(te_style, dtype=np.float32) * STYLE_WEIGHT),
    )

def main_v47():
    print("\n========== V47 FINAL CONFIGURATION ==========", flush=True)
    print("V46 winner: V36_external_dense05_050; mass=0.5; blend=0.5", flush=True)
    full = np.arange(len(y), dtype=np.int64)
    # V36 stacker: same group-disjoint inner OOF and full-training heads.
    ob, ospec = inner_oof_base_probabilities(full)
    stacker = meta_fit(full, ob, ospec)
    del ob, ospec
    x_train, x_test = make_full_train_test_features()
    short_train = WORD_COUNTS <= SPECIALIST_TRAIN_MAX_WORDS
    assert np.unique(y[short_train]).size == K
    st, se = make_full_style_features(short_train)
    xs_train = hstack([x_train[short_train], st], format="csr", dtype=np.float32)
    xs_test = hstack([x_test, se], format="csr", dtype=np.float32)
    pb = safe_predict_proba(fit_with_warning(make_lr(), x_train, y), x_test)
    ps = safe_predict_proba(fit_with_warning(make_lr(), xs_train, y[short_train]), xs_test)
    short = TEST_WORD_COUNTS <= BLEND_MAX_WORDS
    p = pb.copy()
    p[short] = .5 * pb[short] + .5 * ps[short]
    if short.any():
        pm = safe_predict_proba(stacker, make_meta_features(pb[short], ps[short], TEST_WORD_COUNTS[short]))
        p[short] = .85 * p[short] + .15 * pm
    assert np.array_equal(p[~short], pb[~short])
    del x_train, x_test, xs_train, xs_test, st, se, stacker, pb, ps
    gc.collect()
    print("\n========== V47 EXTERNAL DENSE FULL FIT ==========", flush=True)
    d05 = sparse_expert(full, None, EXTERNAL, dense=True, mass=.5)
    final = .5 * p + .5 * d05
    for q in (p, d05, final):
        assert q.shape == (len(test_df), K) and np.isfinite(q).all()
        assert np.allclose(q.sum(axis=1), 1., atol=1e-5)
    ids = test_df["id"].to_numpy()
    pred = le.inverse_transform(final.argmax(1))
    ref = le.inverse_transform(p.argmax(1))
    submission = pd.DataFrame({"id": ids, "model": pred})
    assert submission.id.is_unique and submission.model.isin(le.classes_).all()
    output = WORK_DIR / "submission.parquet"
    submission.to_parquet(output, index=False)
    submission.to_parquet(WORK_DIR / "v47_external_dense05_050_submission.parquet", index=False)
    pd.DataFrame({"id": ids, "model": ref}).to_parquet(OUT_DIR / "v36_baseline_same_run.parquet", index=False)
    pd.DataFrame({"id": ids, "word_count": TEST_WORD_COUNTS, "v36_prediction": ref,
                  "external_dense_prediction": le.inverse_transform(d05.argmax(1)),
                  "v47_prediction": pred, "changed": ref != pred,
                  "v36_max_proba": p.max(1), "v47_max_proba": final.max(1)}).to_csv(OUT_DIR / "prediction_diagnostics.csv", index=False)
    print("\n========== V47 SUBMISSION COMPLETE ==========", flush=True)
    print("Test rows:", len(test_df), "External rows:", len(EXT_TEXT), flush=True)
    print("Changed vs V36:", int((ref != pred).sum()), flush=True)
    print("Submission:", output, flush=True)
    print(submission.head(10).to_string(index=False), flush=True)
    print("V46 validation OOF=0.490082, Extra=0.496747; V47 Public LB unknown.", flush=True)

if __name__ == "__main__":
    main_v47()
