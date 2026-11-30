import os
import json
import gc
from pathlib import Path
import zipfile

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORK = Path("/kaggle/working")
KAGGLE_WORK.mkdir(parents=True, exist_ok=True)


def _full_flag(value):
    return value is True or value == 1 or (isinstance(value, str) and value.strip().lower() in {"1", "true", "yes"})


def _has_weights(root):
    return any((root / name).is_file() for name in (
        "model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json"))


def _has_tokenizer(root):
    return any((root / name).is_file() for name in (
        "tokenizer.json", "tokenizer_config.json", "spm.model", "vocab.txt"))


def _find_final_stage3_input():
    # INPUT ONLY: never depend on a prior run's /kaggle/working.
    found = []
    for mp in KAGGLE_INPUT.rglob("ntl_meta.json"):
        root = mp.parent
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (m.get("kind") == "modernbert" and m.get("stage") == "stage3_target"
                and _full_flag(m.get("final")) and _has_weights(root) and _has_tokenizer(root)):
            found.append((root, m))
    if len(found) > 1:
        raise RuntimeError("Multiple final Stage3 datasets attached: " + str([str(p) for p, _ in found]))
    return found[0] if found else None


def _modern_base_candidate(p):
    try:
        config = json.loads((p / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not (_has_weights(p) and _has_tokenizer(p)):
        return False
    if (p / "ntl_meta.json").exists():
        return False
    if any("ForSequenceClassification" in a for a in config.get("architectures", [])):
        return False
    return (config.get("model_type") == "modernbert" and
            config.get("hidden_size") == 768 and config.get("num_hidden_layers") == 22)


def _get_pretrained_modernbert():
    explicit = os.environ.get("NTL_PRETRAINED_MODERNBERT", "").strip()
    if explicit:
        path = Path(explicit)
        if not _modern_base_candidate(path):
            raise RuntimeError("NTL_PRETRAINED_MODERNBERT must point to pretrained ModernBERT-base directory: " + explicit)
        return str(path), True
    for cfg in KAGGLE_INPUT.rglob("config.json"):
        if _modern_base_candidate(cfg.parent):
            return str(cfg.parent), True
    # If the pretrained backbone was added as a ZIP, safely extract into current run.
    for zp in sorted(KAGGLE_INPUT.rglob("*.zip")):
        if "modernbert" not in zp.name.lower():
            continue
        root = KAGGLE_WORK / "_v56_pretrained_modernbert"
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            for member in z.infolist():
                candidate = (root / member.filename).resolve()
                if not candidate.is_relative_to(root.resolve()):
                    raise ValueError("Unsafe model zip path: " + member.filename)
            z.extractall(root)
        for cfg in root.rglob("config.json"):
            if _modern_base_candidate(cfg.parent):
                return str(cfg.parent), True
    # Internet-enabled interactive notebooks may fetch the public base model.
    # Hidden competition reruns often have network disabled; local Input is recommended.
    if os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None:
        raise FileNotFoundError(
            "Competition rerun lacks offline pretrained ModernBERT-base. Add the pretrained model as Kaggle Input, or attach the FULL trained Stage3 checkpoint.")
    if os.environ.get("NTL_ALLOW_HF_DOWNLOAD", "0") == "1":
        print("[V56] Downloading ModernBERT-base to /kaggle/working (interactive mode only).", flush=True)
        from huggingface_hub import snapshot_download
        target = KAGGLE_WORK / "_v56_pretrained_download"
        snapshot_download(repo_id="answerdotai/ModernBERT-base", local_dir=str(target))
        if not _modern_base_candidate(target):
            raise RuntimeError("Downloaded ModernBERT-base files incomplete: " + str(target))
        return str(target), True
    raise FileNotFoundError(
        "Pretrained ModernBERT-base not found in Kaggle Input. Add it as Input, or set NTL_ALLOW_HF_DOWNLOAD=1 when Internet is enabled.")


def _competition_train_size():
    import pandas as pd
    for root in (KAGGLE_INPUT / "competitions/name-that-llm", KAGGLE_INPUT / "name-that-llm"):
        if (root / "train.csv").is_file():
            return len(pd.read_csv(root / "train.csv", usecols=["model"]))
    raise FileNotFoundError("Competition train.csv missing. Add Name That LLM competition data.")


input_stage3 = _find_final_stage3_input()
if input_stage3:
    ckpt_dir, ckpt_meta = input_stage3
    expected = _competition_train_size()
    if int(ckpt_meta.get("fit_rows", -1)) != expected:
        raise ValueError(f"Stage3 checkpoint trained on {ckpt_meta.get('fit_rows')} official rows; current official train has {expected}.")
    print("[V56 ONECLICK] Reusing full-data Stage3 from Kaggle Input:", ckpt_dir, flush=True)
    os.environ["NTL_V56_CHECKPOINT"] = str(ckpt_dir)
else:
    print("[V56 ONECLICK] No Stage3 in /kaggle/input: must train Stage1 -> Stage2 -> Stage3 in this run.", flush=True)
    PRETRAINED_MODERN_DIR, LOCAL_PRETRAINED = _get_pretrained_modernbert()
    print("[V56 ONECLICK] Base ModernBERT:", PRETRAINED_MODERN_DIR, flush=True)
    os.environ["NTL_FINAL"] = "1"
    # Training code runs next, inside a function to avoid variable collisions with submission code.
    __V56_NEEDS_TRAINING__ = True

def _train_v56_stage3(PRETRAINED_MODERN_DIR, LOCAL_PRETRAINED):
    # ============================================================
    # V56 ModernBERT: open-pool pretrain + official mixed/target adaptation
    # 1단계: 오픈 풀만으로 학습
    # 2단계: train.csv(×TRAIN_REPEAT) + 1단계에서 안 쓴 풀 행을 섞어 이어 학습
    # ============================================================
    import os
    import gc
    import json
    import math
    import time
    import random
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import balanced_accuracy_score
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        get_cosine_schedule_with_warmup,
    )


    # 1. 설정
    MODEL_KIND = "modernbert"  # V56: dedicated ModernBERT experiment
    FINAL = True  # all official rows, also during competition rerun

    SEED = 42
    HOLDOUT_SEED = 2026            # 제출 노트북과 반드시 동일
    N_HOLDOUT_PROMPTS = 30         # 제출 노트북과 반드시 동일

    CONFIGS = {
        "modernbert": dict(
            model_name="answerdotai/ModernBERT-base",
            max_len=384, batch=16, accum=2, eval_batch=64,
            stage1_rows=40_000, stage1_epochs=1, stage1_lr=4e-5,
            stage2_pool_rows=10_000, train_repeat=3, stage2_epochs=1, stage2_lr=1.5e-5,
            stage3_epochs=1, stage3_lr=6e-6,
            weight_decay=0.01,
        ),
        "qwen": dict(
            model_name="Qwen/Qwen2.5-1.5B",
            max_len=384, batch=8, accum=2, eval_batch=16,
            stage1_rows=40_000, stage1_epochs=1, stage1_lr=1e-4,
            stage2_pool_rows=10_000, train_repeat=5, stage2_epochs=1, stage2_lr=3e-5,
            weight_decay=0.0,
            lora_r=16, lora_alpha=32, lora_dropout=0.05,
        ),
    }
    CFG = CONFIGS[MODEL_KIND]

    # 오픈 풀 필터
    POOL_SLUG_HINTS = ("open-pool", "open_pool")
    POOL_MIN_WORDS, POOL_MAX_WORDS = 20, 320
    MATCH_WEIGHT_CAP = 5.0
    LABEL_MAP = {}                 # 풀 라벨 이름이 대회 라벨과 다르면 {"풀라벨": "대회라벨"}로 지정

    WORK_DIR = Path("/kaggle/working")
    INPUT_DIR = Path("/kaggle/input")
    OUT_ROOT = WORK_DIR / "v56_modernbert"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    assert torch.cuda.is_available(), "GPU를 활성화하세요."
    print("GPU:", torch.cuda.get_device_name(0), "| kind:", MODEL_KIND, "| FINAL:", FINAL)


    def seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


    seed_everything(SEED)


    # 2. 대회 데이터 + 홀드아웃 분할 (제출 노트북과 동일한 함수)
    DATA_DIR = next(
        (p for p in (INPUT_DIR / "competitions/name-that-llm", INPUT_DIR / "name-that-llm")
         if (p / "train.csv").exists()),
        None,
    )
    if DATA_DIR is None:
        raise FileNotFoundError("대회 데이터를 Input에 추가하세요.")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    train_text = train_df["text"].fillna("").astype(str).tolist()
    test_text = test_df["text"].fillna("").astype(str).tolist()

    le = LabelEncoder().fit(train_df["model"].astype(str))
    CLASSES = list(le.classes_)
    K = len(CLASSES)
    assert K == 18
    y_train = le.transform(train_df["model"].astype(str))


    def holdout_mask(prompt_ids):
        prompts = sorted({str(p) for p in prompt_ids})
        rng = np.random.RandomState(HOLDOUT_SEED)
        chosen = set(rng.choice(prompts, size=N_HOLDOUT_PROMPTS, replace=False).tolist())
        return np.array([str(p) in chosen for p in prompt_ids])


    HOLD = holdout_mask(train_df["prompt_id"].to_numpy())
    HOLD_IDX = np.flatnonzero(HOLD)
    FIT_IDX = np.arange(len(train_df)) if FINAL else np.flatnonzero(~HOLD)
    print("Train rows used:", len(FIT_IDX), "| holdout rows:", 0 if FINAL else len(HOLD_IDX))


    # 3. 오픈 풀 로더 (제출 노트북과 동일한 함수)
    def text_key(s):
        return " ".join(str(s).split()).casefold()


    def normalize_label(raw, classes_lower):
        s = str(raw).strip()
        if s in LABEL_MAP:
            return LABEL_MAP[s]
        for cand in (s, s.split("/")[-1], s.split(":")[-1]):
            hit = classes_lower.get(cand.strip().lower())
            if hit is not None:
                return hit
        return None


    def load_open_pool(exclude_texts, max_per_class=None, seed=SEED):
        files = sorted(
            p for p in INPUT_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in (".parquet", ".csv")
            and any(h in str(p).lower() for h in POOL_SLUG_HINTS)
        )
        if not files:
            raise FileNotFoundError("crtproduction/name-that-llm-open-pool 을 Input에 추가하세요.")
        text_cols = ("text", "passage", "response", "completion", "output", "content")
        label_cols = ("model", "label", "target", "model_name", "source_model")
        frames = []
        for f in files:
            df = pd.read_parquet(f) if f.suffix.lower() == ".parquet" else pd.read_csv(f)
            tc = next((c for c in text_cols if c in df.columns), None)
            lc = next((c for c in label_cols if c in df.columns), None)
            if tc is None or lc is None:
                print(f"[skip] {f.name}: columns={df.columns.tolist()[:12]}")
                continue
            part = pd.DataFrame({"text": df[tc], "label": df[lc]})
            part["w"] = df["match_weight"] if "match_weight" in df.columns else 1.0
            frames.append(part)
            print(f"Pool file {f.name}: {len(df)} rows (text={tc}, label={lc})")
        if not frames:
            raise ValueError("오픈 풀에서 text/label 컬럼을 찾지 못했습니다. 컬럼명을 확인하세요.")
        z = pd.concat(frames, ignore_index=True).dropna(subset=["text", "label"])
        z["text"] = z["text"].astype(str)
        classes_lower = {c.lower(): c for c in CLASSES}
        z["model"] = z["label"].map(lambda v: normalize_label(v, classes_lower))
        unmatched = z.loc[z["model"].isna(), "label"].astype(str).value_counts()
        if len(unmatched):
            print("Unmatched pool labels (LABEL_MAP으로 매핑 가능):\n", unmatched.head(30).to_string())
        z = z[z["model"].notna()].copy()
        z["w"] = pd.to_numeric(z["w"], errors="coerce").fillna(1.0).clip(0, MATCH_WEIGHT_CAP)
        z = z[z["w"] > 0]
        n_words = z["text"].str.split().str.len()
        z = z[n_words.between(POOL_MIN_WORDS, POOL_MAX_WORDS)].copy()
        z["key"] = z["text"].map(text_key)
        z = z[~z["key"].isin(set(map(text_key, exclude_texts)))]
        z = z[z.groupby("key")["model"].transform("nunique") == 1].drop_duplicates("key")
        if max_per_class:
            z = pd.concat(
                [part.sample(n=min(len(part), max_per_class), weights=part["w"] + 1e-3, random_state=seed)
                 for _, part in z.groupby("model")],
                ignore_index=True,
            )
        z["y"] = le.transform(z["model"])
        counts = z["model"].value_counts().reindex(CLASSES, fill_value=0)
        print("Pool retained:", len(z), "\n", counts.to_string())
        return z.reset_index(drop=True)[["text", "y", "w"]]


    POOL = load_open_pool(train_text + test_text)


    def sample_per_class(df, n_total, seed):
        per = max(1, n_total // K)
        parts = []
        for _, part in df.groupby("y"):
            n = min(len(part), per)
            if n:
                parts.append(part.sample(n=n, weights=part["w"] + 1e-3, random_state=seed))
        return pd.concat(parts)


    def balanced_weights(labels, src_w):
        w = np.asarray(src_w, dtype=np.float64).copy()
        for c in range(K):
            m = labels == c
            if m.any():
                w[m] *= (len(labels) / K) / w[m].sum()
        return (w / w.mean()).astype(np.float32)


    stage1 = sample_per_class(POOL, CFG["stage1_rows"], SEED)
    print("Stage1 class coverage:", len(np.unique(stage1["y"])), "/", K)
    rest = POOL.drop(index=stage1.index)
    stage2_pool = sample_per_class(rest, CFG["stage2_pool_rows"], SEED + 1) if len(rest) else rest.iloc[:0]
    print("Stage1 pool rows:", len(stage1), "| Stage2 pool rows:", len(stage2_pool))


    # 4. 모델
    def build_model():
        name = PRETRAINED_MODERN_DIR
        tok = AutoTokenizer.from_pretrained(name, local_files_only=LOCAL_PRETRAINED)
        id2label = {i: c for i, c in enumerate(CLASSES)}
        label2id = {c: i for i, c in enumerate(CLASSES)}
        if MODEL_KIND == "qwen":
            from peft import LoraConfig, TaskType, get_peft_model
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "right"
            model = AutoModelForSequenceClassification.from_pretrained(
                name, num_labels=K, id2label=id2label, label2id=label2id,
                torch_dtype=torch.float16,
            )
            model.config.pad_token_id = tok.pad_token_id
            model.config.use_cache = False
            lora = LoraConfig(
                task_type=TaskType.SEQ_CLS, r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
                lora_dropout=CFG["lora_dropout"],
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"],
                modules_to_save=["score"],
            )
            model = get_peft_model(model, lora)
            # 학습되는 가중치(LoRA, score head)는 fp32로 유지 (T4는 bf16 미지원)
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.print_trainable_parameters()
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                name, num_labels=K, id2label=id2label, label2id=label2id,
                attn_implementation="sdpa", torch_dtype=torch.float32,
                local_files_only=LOCAL_PRETRAINED,
            )
        return tok, model.to(device)


    tokenizer, model = build_model()


    # 5. 데이터로더 (길이 버킷팅으로 패딩 낭비 감소)
    class TrainDS(Dataset):
        def __init__(self, texts, labels, weights):
            self.texts, self.labels, self.weights = texts, labels, weights

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, i):
            return self.texts[i], int(self.labels[i]), float(self.weights[i])


    def collate(items):
        enc = tokenizer([t for t, _, _ in items], padding=True, truncation=True,
                        max_length=CFG["max_len"], return_tensors="pt")
        return (enc,
                torch.tensor([l for _, l, _ in items], dtype=torch.long),
                torch.tensor([w for _, _, w in items], dtype=torch.float32))


    def make_batches(lengths, batch_size, shuffle, seed=0):
        idx = np.arange(len(lengths))
        if not shuffle:
            order = np.argsort(lengths, kind="stable")
            return [order[i:i + batch_size].tolist() for i in range(0, len(order), batch_size)]
        rng = np.random.RandomState(seed)
        rng.shuffle(idx)
        batches, chunk = [], batch_size * 50
        for s in range(0, len(idx), chunk):
            part = idx[s:s + chunk]
            part = part[np.argsort(lengths[part], kind="stable")]
            batches += [part[i:i + batch_size].tolist() for i in range(0, len(part), batch_size)]
        rng.shuffle(batches)
        return batches


    @torch.inference_mode()
    def predict_probs(texts, bs):
        model.eval()
        out = np.zeros((len(texts), K), dtype=np.float32)
        for b in make_batches(np.array([len(t) for t in texts]), bs, shuffle=False):
            enc = tokenizer([texts[i] for i in b], padding=True, truncation=True,
                            max_length=CFG["max_len"], return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**enc).logits
            out[b] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        return out


    def eval_holdout(tag):
        if FINAL:
            return None
        p = predict_probs([train_text[i] for i in HOLD_IDX], CFG["eval_batch"])
        ba = balanced_accuracy_score(y_train[HOLD_IDX], p.argmax(1))
        print(f"[{tag}] holdout balanced accuracy = {ba:.4f}", flush=True)
        return p, ba


    def train_stage(texts, labels, weights, epochs, lr, tag):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=CFG["weight_decay"])
        B, accum = CFG["batch"], CFG["accum"]
        lengths = np.array([len(t) for t in texts])
        n_batches = math.ceil(len(texts) / B)
        total = epochs * math.ceil(n_batches / accum)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
        scaler = torch.amp.GradScaler("cuda")
        ds = TrainDS(texts, labels, weights)
        for ep in range(epochs):
            model.train()
            batches = make_batches(lengths, B, shuffle=True, seed=SEED + 100 * ep + len(tag))
            loader = DataLoader(ds, batch_sampler=batches, collate_fn=collate, num_workers=0)
            opt.zero_grad(set_to_none=True)
            t0, ema = time.time(), None
            for step, (enc, yb, wb) in enumerate(loader, 1):
                enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
                yb, wb = yb.to(device), wb.to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**enc).logits
                loss = (F.cross_entropy(logits.float(), yb, reduction="none") * wb).sum() / wb.sum().clamp(min=1e-6)
                scaler.scale(loss / accum).backward()
                if step % accum == 0 or step == len(batches):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
                if step % 200 == 0:
                    el = time.time() - t0
                    print(f"[{tag}] ep{ep + 1}/{epochs} step {step}/{len(batches)} "
                          f"loss {ema:.4f} | {el / 60:.1f}m, eta {el / step * (len(batches) - step) / 60:.1f}m",
                          flush=True)
            eval_holdout(f"{tag} ep{ep + 1}")
            gc.collect()
            torch.cuda.empty_cache()


    # 6. 1단계: 풀만으로 학습
    s1_texts = stage1["text"].tolist()
    s1_y = stage1["y"].to_numpy()
    s1_w = balanced_weights(s1_y, stage1["w"].to_numpy())
    train_stage(s1_texts, s1_y, s1_w, CFG["stage1_epochs"], CFG["stage1_lr"], "stage1")


    # 7. 2단계: train.csv(×repeat) + 새 풀 행
    rep = CFG["train_repeat"]
    tr_texts = [train_text[i] for i in FIT_IDX] * rep
    tr_y = np.tile(y_train[FIT_IDX], rep)
    s2_texts = tr_texts + stage2_pool["text"].tolist()
    s2_y = np.concatenate([tr_y, stage2_pool["y"].to_numpy()])
    s2_src = np.concatenate([np.ones(len(tr_texts)), stage2_pool["w"].to_numpy()])
    s2_w = balanced_weights(s2_y, s2_src)
    print("Stage2 rows:", len(s2_texts), f"(train×{rep}={len(tr_texts)})")
    train_stage(s2_texts, s2_y, s2_w, CFG["stage2_epochs"], CFG["stage2_lr"], "stage2")


    # V56: save both mixed adaptation and target-only adaptation.
    def save_checkpoint(tag):
        out_dir = OUT_ROOT / (tag + ("_final" if FINAL else "_holdout"))
        out_dir.mkdir(parents=True, exist_ok=True)
        ev = eval_holdout(tag)
        if ev is not None:
            np.save(out_dir / "holdout_probs.npy", ev[0])
            np.save(out_dir / "holdout_index.npy", HOLD_IDX)
        model.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)
        meta = {
            "kind": "modernbert", "stage": tag, "final": FINAL,
            "classes": CLASSES, "max_len": CFG["max_len"],
            "holdout_seed": HOLDOUT_SEED,
            "n_holdout_prompts": N_HOLDOUT_PROMPTS,
            "holdout_ba": None if ev is None else float(ev[1]),
            "config": dict(CFG),
            "fit_rows": int(len(FIT_IDX)),
        }
        (out_dir / "ntl_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("[V56 SAVED]", out_dir, "holdout BA:", meta["holdout_ba"], flush=True)
        return out_dir

    stage2_dir = save_checkpoint("stage2_mixed")

    # Stage 3: truly target-only fine-tuning, rather than mixing in out-of-domain pool.
    # This also exposes whether a final target adaptation step helps.
    fit_texts = [train_text[i] for i in FIT_IDX]
    fit_y = y_train[FIT_IDX]
    fit_weights = balanced_weights(fit_y, np.ones(len(fit_y), dtype=np.float32))
    print("[stage3] official-only rows:", len(fit_texts), flush=True)
    train_stage(fit_texts, fit_y, fit_weights,
                CFG["stage3_epochs"], CFG["stage3_lr"], "stage3_target")
    stage3_dir = save_checkpoint("stage3_target")
    print("\n========== V56 CHECKPOINTS ==========", flush=True)
    print("Stage2:", stage2_dir)
    print("Stage3:", stage3_dir)
    if not FINAL:
        print("Validation only. Do not submit these holdout-trained checkpoints.")
        print("Compare with the V55 holdout using v56_compare_holdout.py.")
    else:
        print("Full-data models trained; choose stage2/stage3 based on PREVIOUS holdout experiment.")

    # Release training model's GPU memory before frozen feature extraction.
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return stage3_dir

if input_stage3 is None:
    ckpt_dir = _train_v56_stage3(PRETRAINED_MODERN_DIR, LOCAL_PRETRAINED)
    os.environ["NTL_V56_CHECKPOINT"] = str(ckpt_dir)
    print("[V56 ONECLICK] Stage3 ready:", ckpt_dir, flush=True)


# V56 FINAL SUBMISSION — Stage3 full-data checkpoint + V55 blend
import os
import gc
import re
import json
import random
import hashlib
import zipfile
import warnings
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from scipy.sparse import hstack, vstack, csr_matrix
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.preprocessing import StandardScaler, normalize, LabelEncoder
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning


# 1. 설정
SEED = 42
MAX_LENGTH = 256          # frozen 인코더용 (V47과 동일하게 유지)
BATCH_SIZE = 8
MID_LAYER = -5
MODERN_BATCH_SIZE = 8
LARGE_BATCH_SIZE = 4
USE_CACHE = True

HOLDOUT_SEED = 2026       # 학습 노트북과 반드시 동일
N_HOLDOUT_PROMPTS = 30
IS_RERUN = os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None
RUN_HOLDOUT = False  # final checkpoint trained on all official labels; no holdout scoring

# 오픈 풀 SGD
POOL_SLUG_HINTS = ("open-pool", "open_pool")
POOL_MIN_WORDS, POOL_MAX_WORDS = 20, 320
MATCH_WEIGHT_CAP = 5.0
POOL_MAX_PER_CLASS = 8000    # 메모리 부족 시 5000으로
LABEL_MAP = {}
SGD_ALPHA = 1e-6
SGD_EPOCHS = 3
SGD_CHUNK = 8192
SGD_TRAIN_WEIGHT = 5.0       # train.csv 행 가중치 (train ×5와 같은 효과)

# 파인튜닝 분류기 추론 배치
FT_BATCH = {"modernbert": 32, "qwen": 16}

# V55: Actual submitted blend MUST match the tested candidate.
# blend9010: observed holdout best (0.5074); classic_only: known V47 champion (LB 0.471).
# Test both separately. This is NOT a claim that 90:10 improves public LB.
SUBMISSION_MODE = "modern010"  # fixed, validated V56 submission blend
if SUBMISSION_MODE not in {"blend9010", "classic_only", "modern010", "modern015"}:
    raise ValueError("NTL_SUBMISSION_MODE must be modern010, modern015, blend9010 or classic_only")
BLEND_CONFIG = (
    {"weights": {"classic": 0.81, "pool_sgd": 0.09, "modernbert": 0.10},
     "temperatures": {"classic": 0.75, "pool_sgd": 3.0, "modernbert": 1.0}}
    if SUBMISSION_MODE == "modern010" else
    {"weights": {"classic": 0.765, "pool_sgd": 0.085, "modernbert": 0.15},
     "temperatures": {"classic": 0.75, "pool_sgd": 3.0, "modernbert": 1.0}}
    if SUBMISSION_MODE == "modern015" else
    {"weights": {"classic": 0.9, "pool_sgd": 0.1},
     "temperatures": {"classic": 0.75, "pool_sgd": 3.0}}
    if SUBMISSION_MODE == "blend9010" else
    {"weights": {"classic": 1.0}, "temperatures": {"classic": 1.0}}
)
if SUBMISSION_MODE in {"modern010", "modern015"}:
    # Never use target holdout to calibrate a model trained with all official labels.
    RUN_HOLDOUT = False
print("V56 submission mode:", SUBMISSION_MODE, "| pinned blend:", BLEND_CONFIG)
TEMPERATURE_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
WEIGHT_STEP = 0.1

WORK_DIR = Path("/kaggle/working")
INPUT_DIR = Path("/kaggle/input")
OUT_DIR = WORK_DIR / "v56_modernbert_submission_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
torch.set_num_threads(2)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "Kaggle Settings에서 GPU를 활성화하세요."
print("GPU:", torch.cuda.get_device_name(0), "| rerun:", IS_RERUN, "| holdout:", RUN_HOLDOUT)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(SEED)


# 2. 데이터 + 홀드아웃 분할
DATA_DIR = next(
    (p for p in (INPUT_DIR / "competitions/name-that-llm", INPUT_DIR / "name-that-llm")
     if (p / "train.csv").exists()),
    None,
)
if DATA_DIR is None:
    raise FileNotFoundError("Name That LLM 대회 데이터를 Kaggle Input에 추가하세요.")

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")
train_text = train_df["text"].fillna("").astype(str).tolist()
test_text = test_df["text"].fillna("").astype(str).tolist()
assert len(test_df) > 0 and test_df["id"].is_unique

le = LabelEncoder()
y = le.fit_transform(train_df["model"].astype(str))
CLASSES = list(le.classes_)
K = len(CLASSES)
assert K == 18
groups = train_df["prompt_id"].to_numpy()
N_TRAIN = len(train_df)


def holdout_mask(prompt_ids):
    prompts = sorted({str(p) for p in prompt_ids})
    rng = np.random.RandomState(HOLDOUT_SEED)
    chosen = set(rng.choice(prompts, size=N_HOLDOUT_PROMPTS, replace=False).tolist())
    return np.array([str(p) in chosen for p in prompt_ids])


HOLD = holdout_mask(groups)
HOLD_IDX = np.flatnonzero(HOLD)
FIT_IDX = np.flatnonzero(~HOLD)
print("Train:", train_df.shape, "| test:", len(test_df), "| holdout rows:", len(HOLD_IDX))


def text_key(s):
    return " ".join(str(s).split()).casefold()


# 3. Harvest 외부 데이터 (V47과 동일, classic 구성 요소에서만 사용)
EXTERNAL_FILES = ["/kaggle/input/datasets/willrice/name-that-llm-openrouter-harvest/passages.csv"]
EXTERNAL_SLUGS = ("name-that-llm-openrouter-harvest",)
MAX_EXTERNAL_PER_CLASS = 1500


def load_external():
    path = Path(EXTERNAL_FILES[0])
    if not path.is_file():
        matches = sorted(p for p in INPUT_DIR.rglob("passages.csv") if EXTERNAL_SLUGS[0] in str(p).lower())
        if len(matches) != 1:
            raise FileNotFoundError("Attach OpenRouter Harvest passages.csv; set EXTERNAL_FILES if needed.")
        path = matches[0]
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"Expected text and label; found {df.columns.tolist()}")
    z = df.dropna(subset=["text", "label"]).copy()
    z["model"] = z.label.astype(str).str.strip()
    z["text"] = z.text.astype(str)
    z = z[z.model.isin(CLASSES)].copy()
    if "finish_reason" in z:
        z = z[z.finish_reason.astype(str).str.lower().eq("stop")].copy()
    if {"requested_model", "served_model"}.issubset(z.columns):
        valid = (z.requested_model.astype(str).str.strip().str.lower()
                 == z.served_model.astype(str).str.strip().str.lower())
        z = z[valid].copy()
    z["key"] = z.text.map(text_key)
    z = z[~z.key.isin(set(map(text_key, train_text))) & z.text.str.split().str.len().between(30, 300)]
    z = z[z.groupby("key").model.transform("nunique") == 1].drop_duplicates("key")
    z = pd.concat([part.sample(n=min(len(part), MAX_EXTERNAL_PER_CLASS), random_state=42)
                   for _, part in z.groupby("model")], ignore_index=True)
    z = z[~z.key.isin(set(map(text_key, test_text)))].copy()
    if not len(z):
        raise ValueError("No usable external rows after filtering.")
    print("Harvest retained:", len(z), flush=True)
    return z.text.tolist(), le.transform(z.model)


EXT_TEXT, EXT_Y = load_external()
EXTERNAL = (EXT_TEXT, EXT_Y)


# 4. 오픈 풀 로더 (학습 노트북과 동일)
def normalize_label(raw, classes_lower):
    s = str(raw).strip()
    if s in LABEL_MAP:
        return LABEL_MAP[s]
    for cand in (s, s.split("/")[-1], s.split(":")[-1]):
        hit = classes_lower.get(cand.strip().lower())
        if hit is not None:
            return hit
    return None


def load_open_pool(exclude_texts, max_per_class=None, seed=SEED):
    files = sorted(
        p for p in INPUT_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".parquet", ".csv")
        and any(h in str(p).lower() for h in POOL_SLUG_HINTS)
    )
    if not files:
        raise FileNotFoundError("crtproduction/name-that-llm-open-pool 을 Input에 추가하세요.")
    text_cols = ("text", "passage", "response", "completion", "output", "content")
    label_cols = ("model", "label", "target", "model_name", "source_model")
    frames = []
    for f in files:
        df = pd.read_parquet(f) if f.suffix.lower() == ".parquet" else pd.read_csv(f)
        tc = next((c for c in text_cols if c in df.columns), None)
        lc = next((c for c in label_cols if c in df.columns), None)
        if tc is None or lc is None:
            print(f"[skip] {f.name}: columns={df.columns.tolist()[:12]}")
            continue
        part = pd.DataFrame({"text": df[tc], "label": df[lc]})
        part["w"] = df["match_weight"] if "match_weight" in df.columns else 1.0
        frames.append(part)
        print(f"Pool file {f.name}: {len(df)} rows (text={tc}, label={lc})")
    if not frames:
        raise ValueError("오픈 풀에서 text/label 컬럼을 찾지 못했습니다. 컬럼명을 확인하세요.")
    z = pd.concat(frames, ignore_index=True).dropna(subset=["text", "label"])
    z["text"] = z["text"].astype(str)
    classes_lower = {c.lower(): c for c in CLASSES}
    z["model"] = z["label"].map(lambda v: normalize_label(v, classes_lower))
    unmatched = z.loc[z["model"].isna(), "label"].astype(str).value_counts()
    if len(unmatched):
        print("Unmatched pool labels (LABEL_MAP으로 매핑 가능):\n", unmatched.head(30).to_string())
    z = z[z["model"].notna()].copy()
    z["w"] = pd.to_numeric(z["w"], errors="coerce").fillna(1.0).clip(0, MATCH_WEIGHT_CAP)
    z = z[z["w"] > 0]
    n_words = z["text"].str.split().str.len()
    z = z[n_words.between(POOL_MIN_WORDS, POOL_MAX_WORDS)].copy()
    z["key"] = z["text"].map(text_key)
    z = z[~z["key"].isin(set(map(text_key, exclude_texts)))]
    z = z[z.groupby("key")["model"].transform("nunique") == 1].drop_duplicates("key")
    if max_per_class:
        z = pd.concat(
            [part.sample(n=min(len(part), max_per_class), weights=part["w"] + 1e-3, random_state=seed)
             for _, part in z.groupby("model")],
            ignore_index=True,
        )
    z["y"] = le.transform(z["model"])
    counts = z["model"].value_counts().reindex(CLASSES, fill_value=0)
    print("Pool retained:", len(z), "\n", counts.to_string())
    return z.reset_index(drop=True)[["text", "y", "w"]]


def balanced_weights(labels, src_w):
    w = np.asarray(src_w, dtype=np.float64).copy()
    for c in range(K):
        m = labels == c
        if m.any():
            w[m] *= (len(labels) / K) / w[m].sum()
    return (w / w.mean()).astype(np.float32)


# 테스트 텍스트와 겹치는 풀 행은 학습에서 제외
POOL = load_open_pool(train_text + test_text, max_per_class=POOL_MAX_PER_CLASS)


# 5. 모델 경로 탐색 유틸
def read_cfg(path):
    try:
        return json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def has_weights(path):
    return any((Path(path) / n).exists() for n in (
        "model.safetensors", "pytorch_model.bin",
        "model.safetensors.index.json", "pytorch_model.bin.index.json"))


def has_tokenizer(path):
    return any((Path(path) / n).exists() for n in (
        "spm.model", "tokenizer.json", "vocab.txt", "tokenizer_config.json"))


def is_backbone(path, model_types, hidden, layers):
    """사전학습 백본만 선택 (파인튜닝된 분류기 폴더는 제외)."""
    cfg = read_cfg(path)
    if not cfg or not has_weights(path) or not has_tokenizer(path):
        return False
    if (Path(path) / "ntl_meta.json").exists():
        return False
    if any("ForSequenceClassification" in a for a in (cfg.get("architectures") or [])):
        return False
    return (cfg.get("model_type") in model_types and cfg.get("hidden_size") == hidden
            and cfg.get("num_hidden_layers") == layers)


def safe_extract_zip(zip_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as z:
        for member in z.infolist():
            if not (output_dir / member.filename).resolve().is_relative_to(root):
                raise ValueError("Unsafe ZIP path: " + member.filename)
        z.extractall(output_dir)


def find_model(pred, zip_words, extract_name):
    for cfg in INPUT_DIR.rglob("config.json"):
        if pred(cfg.parent):
            return cfg.parent
    for zp in sorted(INPUT_DIR.rglob("*.zip")):
        if all(w in zp.name.lower() for w in zip_words):
            target = WORK_DIR / extract_name
            safe_extract_zip(zp, target)
            for cfg in target.rglob("config.json"):
                if pred(cfg.parent):
                    return cfg.parent
    for cfg in WORK_DIR.rglob("config.json"):
        if pred(cfg.parent):
            return cfg.parent
    return None


DEBERTA_BASE_DIR = find_model(
    lambda p: is_backbone(p, ("deberta-v2", "deberta"), 768, 12) and (Path(p) / "spm.model").exists(),
    ("deberta", "base"), "deberta-extracted")
MODERN_DIR = find_model(lambda p: is_backbone(p, ("modernbert",), 768, 22),
                        ("modernbert",), "modernbert-extracted")
LARGE_DIR = find_model(
    lambda p: is_backbone(p, ("deberta-v2",), 1024, 24) and (Path(p) / "spm.model").exists(),
    ("deberta", "large"), "deberta-v3-large-extracted")
for name, d in (("DeBERTa-v3-base", DEBERTA_BASE_DIR), ("ModernBERT-base", MODERN_DIR),
                ("DeBERTa-v3-large", LARGE_DIR)):
    if d is None:
        raise FileNotFoundError(f"{name} 모델을 Input에서 찾지 못했습니다.")
    print(f"{name}: {d}")


def find_finetuned():
    found = {}
    for meta_path in sorted(INPUT_DIR.rglob("ntl_meta.json")):
        d = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if has_weights(d) and meta.get("kind") not in found:
            found[meta["kind"]] = (d, meta)
            print(f"Fine-tuned {meta['kind']}: {d} (final={meta.get('final')}, "
                  f"holdout_ba={meta.get('holdout_ba')})")
    return found


FINETUNED = find_finetuned()
if not FINETUNED:
    print("[WARN] 파인튜닝된 분류기가 Input에 없습니다. classic + pool_sgd만 사용합니다.")


# 6. Frozen 인코더 mean-pooled 특징 (V47과 동일한 특징, 캐시 포함)
class TextDataset(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]


@torch.inference_mode()
def extract_mean_pooled(model, tok, texts, bs, layers):
    """layers: "last"(last_hidden_state) 또는 hidden_states 인덱스(int)."""
    hidden = model.config.hidden_size
    if not texts:
        return {l: np.empty((0, hidden), dtype=np.float32) for l in layers}
    need_all = any(l != "last" for l in layers)
    loader = DataLoader(
        TextDataset(texts), batch_size=bs, shuffle=False, num_workers=0, pin_memory=True,
        collate_fn=lambda b: tok(b, padding=True, truncation=True,
                                 max_length=MAX_LENGTH, return_tensors="pt"),
    )
    out = {l: [] for l in layers}
    for step, batch in enumerate(loader, 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            res = model(**batch, output_hidden_states=need_all)
        mask = batch["attention_mask"].unsqueeze(-1).float()
        for l in layers:
            h = (res.last_hidden_state if l == "last" else res.hidden_states[l]).float()
            out[l].append(((h * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy())
        if step % 100 == 0:
            print(f"  processed {min(step * bs, len(texts))}/{len(texts)}", flush=True)
    return {l: np.concatenate(v).astype(np.float32) for l, v in out.items()}


def run_backbone(tag, model_dir, use_fast, bs, layers, text_sets, **load_kwargs):
    results, todo = {}, {}
    for label, texts in text_sets.items():
        h = hashlib.sha256()
        h.update(f"{Path(model_dir).resolve()}|{tag}|{layers}|{MAX_LENGTH}|{label}".encode())
        for t in texts:
            b = t.encode("utf-8")
            h.update(len(b).to_bytes(8, "little"))
            h.update(b)
        paths = {l: WORK_DIR / f"feat_{tag}_{label}_{l}_{h.hexdigest()[:16]}.npy" for l in layers}
        if USE_CACHE and all(p.exists() for p in paths.values()):
            arrs = {l: np.load(p) for l, p in paths.items()}
            if all(a.shape[0] == len(texts) and np.isfinite(a).all() for a in arrs.values()):
                print(f"{tag}/{label}: cache loaded")
                results[label] = arrs
                continue
        todo[label] = (texts, paths)
    if todo:
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=use_fast)
        model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, **load_kwargs)
        model = model.float().to(device).eval()
        for p in model.parameters():
            p.requires_grad = False
        for label, (texts, paths) in todo.items():
            print(f"Extracting {tag}/{label} ({len(texts)} texts)", flush=True)
            arrs = extract_mean_pooled(model, tok, texts, bs, layers)
            assert all(np.isfinite(a).all() for a in arrs.values())
            if USE_CACHE:
                for l, p in paths.items():
                    np.save(p, arrs[l])
            results[label] = arrs
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return results


TEXT_SETS = {"train": train_text, "harvest": EXT_TEXT, "test": test_text}

feats = run_backbone("debertabase", DEBERTA_BASE_DIR, False, BATCH_SIZE, [MID_LAYER, "last"], TEXT_SETS)
X_mid_train, X_emb_train = feats["train"][MID_LAYER], feats["train"]["last"]
X_mid_ext, X_emb_ext = feats["harvest"][MID_LAYER], feats["harvest"]["last"]
X_mid_test, X_emb_test = feats["test"][MID_LAYER], feats["test"]["last"]

feats = run_backbone("modernbert", MODERN_DIR, True, MODERN_BATCH_SIZE, ["last"], TEXT_SETS,
                     attn_implementation="sdpa")
X_modern_train, X_modern_ext, X_modern_test = (feats[k]["last"] for k in ("train", "harvest", "test"))

feats = run_backbone("debertalarge", LARGE_DIR, False, LARGE_BATCH_SIZE, ["last"], TEXT_SETS)
X_large_train, X_large_ext, X_large_test = (feats[k]["last"] for k in ("train", "harvest", "test"))
del feats
gc.collect()


# 7. 파인튜닝 분류기 추론 (modernbert / qwen)
@torch.inference_mode()
def finetuned_probs(model_dir, meta, texts):
    kind = meta["kind"]
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if kind == "qwen":
        tok.padding_side = "right"
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=torch.float16)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model.config.pad_token_id = tok.pad_token_id
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=torch.float32,
            attn_implementation="sdpa")
    model.to(device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    assert set(id2label.values()) == set(CLASSES), "분류기 라벨이 대회 클래스와 다릅니다."
    cols = [CLASSES.index(id2label[i]) for i in range(len(id2label))]
    max_len = int(meta.get("max_len", 384))
    bs = FT_BATCH.get(kind, 16)
    out = np.zeros((len(texts), K), dtype=np.float32)
    order = np.argsort([len(t) for t in texts], kind="stable")
    for s in range(0, len(order), bs):
        b = order[s:s + bs]
        enc = tok([texts[i] for i in b], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(**enc).logits
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        out[np.ix_(b, cols)] = p
    del model
    gc.collect()
    torch.cuda.empty_cache()
    assert np.isfinite(out).all()
    return out


# V56: locate exactly the Stage3 FULL-data checkpoint. Training script stores
# `final` as STRING "1" (not JSON boolean True): normalize carefully.
def is_full_flag(val):
    return val is True or val == 1 or (isinstance(val, str) and val.strip().lower() in {"true", "1", "yes"})


def find_v56_final_stage3():
    explicit = os.environ.get("NTL_V56_CHECKPOINT", "").strip()
    locations = []
    if explicit:
        p = Path(explicit)
        if (p / "ntl_meta.json").is_file():
            locations = [p / "ntl_meta.json"]
        else:
            raise FileNotFoundError(f"NTL_V56_CHECKPOINT is not a checkpoint folder: {p}")
    else:
        local = WORK_DIR / "v56_modernbert" / "stage3_target_final" / "ntl_meta.json"
        if local.is_file():
            locations.append(local)
        # Input models are needed for Kaggle Save Version / competition reruns.
        locations += sorted(INPUT_DIR.rglob("ntl_meta.json"))
    candidates = []
    for meta_file in locations:
        try:
            m = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        d = meta_file.parent
        if (m.get("kind") == "modernbert" and m.get("stage") == "stage3_target"
                and is_full_flag(m.get("final")) and has_weights(d)
                and has_tokenizer(d)):
            if list(m.get("classes", [])) != CLASSES:
                raise ValueError(f"Label order mismatch in V56 checkpoint: {d}")
            if int(m.get("fit_rows", -1)) != N_TRAIN:
                raise ValueError(f"Checkpoint was not trained on all {N_TRAIN} rows: {d}")
            candidates.append((d, m))
    # Same checkpoint may be mounted in both work and input. Prefer explicit,
    # else work for interactive runs and require disambiguation for duplicates.
    if not candidates:
        raise FileNotFoundError(
            "No full-data V56 stage3_target_final checkpoint found. "
            "Save the stage3_target_final folder as Kaggle Dataset and Add Input, "
            "or set NTL_V56_CHECKPOINT to its absolute folder path.")
    if len(candidates) > 1:
        paths = [str(p) for p, _ in candidates]
        raise RuntimeError("Multiple Stage3 checkpoints found: " + str(paths)
                           + ". Set NTL_V56_CHECKPOINT explicitly.")
    return candidates[0]


print("[V56] locating stage3_target_final ...", flush=True)
STAGE3_DIR, STAGE3_META = find_v56_final_stage3()
print("[V56] Stage3 full-data checkpoint:", STAGE3_DIR, flush=True)
print("[V56] fit_rows:", STAGE3_META["fit_rows"], "| final:", STAGE3_META["final"], flush=True)
FT_TEST = {"modernbert": finetuned_probs(STAGE3_DIR, STAGE3_META, test_text)}
assert FT_TEST["modernbert"].shape == (len(test_text), K)


def finetuned_holdout(kind):
    d, meta = FINETUNED[kind]
    p_path, i_path = d / "holdout_probs.npy", d / "holdout_index.npy"
    if meta.get("final") or not (p_path.exists() and i_path.exists()):
        print(f"[{kind}] 홀드아웃 확률 없음 (FINAL 모델) → 블렌드 탐색에서 제외")
        return None
    idx = np.load(i_path)
    if not np.array_equal(idx, HOLD_IDX):
        print(f"[{kind}] 홀드아웃 분할 불일치 → 제외 (HOLDOUT_SEED/N_HOLDOUT_PROMPTS 확인)")
        return None
    p = np.load(p_path).astype(np.float32)
    cols = [CLASSES.index(c) for c in meta["classes"]]
    full = np.zeros((len(idx), K), dtype=np.float32)
    full[:, cols] = p
    return full


# 8. classic 구성 요소 (V47 코드, 학습/평가 인덱스를 받도록 일반화)
FEATURE_WEIGHTS = {"char": 1.00, "masked": 0.50, "deberta_last": 0.70,
                   "deberta_mid": 0.50, "modern": 0.50, "large": 0.50}
FEATURE_ORDER = tuple(FEATURE_WEIGHTS)
BASELINE_C = 8.0
SPECIALIST_TRAIN_MAX_WORDS = 120
STYLE_WEIGHT = 0.75
BLEND_MAX_WORDS = 85
INNER_SPLITS = 3
META_C = 0.10
EXTERNAL_MASS = 0.5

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
        return TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=100000,
                               lowercase=False, sublinear_tf=True, dtype=np.float32)
    if kind == "masked":
        return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                               ngram_range=(2, 4), min_df=2, max_features=30000,
                               sublinear_tf=True, dtype=np.float32)
    raise ValueError(kind)


def style_features(text):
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
DENSE_TRAIN = {"deberta_last": X_emb_train, "deberta_mid": X_mid_train,
               "modern": X_modern_train, "large": X_large_train}
TEST_MASKED = [mask_content_words(t) for t in test_text]
TEST_WORD_COUNTS = np.array([len(t.split()) for t in test_text], dtype=np.int32)
TEST_STYLE_MATRIX = np.vstack([style_features(t) for t in test_text])
DENSE_TEST = {"deberta_last": X_emb_test, "deberta_mid": X_mid_test,
              "modern": X_modern_test, "large": X_large_test}
EXTERNAL_VIEWS = {"deberta_last": X_emb_ext, "deberta_mid": X_mid_ext,
                  "modern": X_modern_ext, "large": X_large_ext}


def fit_with_warning(model, x, labels, sample_weight=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, labels, sample_weight=sample_weight)
    if any(issubclass(z.category, ConvergenceWarning) for z in caught):
        print("[WARN] LogisticRegression convergence warning", flush=True)
    return model


def make_lr():
    return LogisticRegression(C=BASELINE_C, class_weight="balanced", solver="lbfgs", max_iter=1000)


def safe_predict_proba(model, x):
    p = model.predict_proba(x)
    if not np.array_equal(model.classes_, np.arange(K)):
        raise ValueError("Model is missing classes")
    if p.shape[1] != K or not np.isfinite(p).all():
        raise ValueError("Invalid probability matrix")
    return p


def stack_views(views):
    return hstack([views[n] * np.float32(FEATURE_WEIGHTS[n]) for n in FEATURE_ORDER],
                  format="csr", dtype=np.float32)


def make_split_features(tr_idx, va_idx):
    """va_idx=None이면 테스트에 적용."""
    tr_idx = np.asarray(tr_idx)
    if va_idx is not None and set(groups[tr_idx]) & set(groups[np.asarray(va_idx)]):
        raise AssertionError("Prompt leakage detected")
    tr_v, va_v = {}, {}
    for name, docs, test_docs in (("char", train_text, test_text), ("masked", TRAIN_MASKED, TEST_MASKED)):
        vec = make_vectorizer(name)
        tr_v[name] = vec.fit_transform([docs[i] for i in tr_idx]).tocsr()
        va_docs = test_docs if va_idx is None else [docs[i] for i in va_idx]
        va_v[name] = vec.transform(va_docs).tocsr()
    for name, values in DENSE_TRAIN.items():
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(values[tr_idx])
        x_va = scaler.transform(DENSE_TEST[name] if va_idx is None else values[va_idx])
        tr_v[name] = csr_matrix(normalize(x_tr).astype(np.float32))
        va_v[name] = csr_matrix(normalize(x_va).astype(np.float32))
    return stack_views(tr_v), stack_views(va_v)


def make_style_features(tr_idx, va_idx, short_local):
    scaler = StandardScaler()
    tr = scaler.fit_transform(STYLE_MATRIX[np.asarray(tr_idx)[short_local]])
    va = scaler.transform(TEST_STYLE_MATRIX if va_idx is None else STYLE_MATRIX[va_idx])
    tr = normalize(np.clip(tr, -5, 5))
    va = normalize(np.clip(va, -5, 5))
    return (csr_matrix(tr.astype(np.float32) * STYLE_WEIGHT),
            csr_matrix(va.astype(np.float32) * STYLE_WEIGHT))


def make_meta_features(p_base, p_special, counts):
    eps = 1e-6
    lb = np.log(np.clip(np.asarray(p_base, dtype=np.float64), eps, 1))
    ls = np.log(np.clip(np.asarray(p_special, dtype=np.float64), eps, 1))
    lb -= lb.mean(axis=1, keepdims=True)
    ls -= ls.mean(axis=1, keepdims=True)
    words = (np.log1p(np.asarray(counts, dtype=np.float64)) / np.log(121)).reshape(-1, 1)
    return np.concatenate([lb, ls, lb - ls, words], axis=1).astype(np.float32)


def base_and_specialist(tr_idx, va_idx):
    """base LR + 짧은 글 스페셜리스트 확률 (va_idx=None → 테스트)."""
    x_tr, x_va = make_split_features(tr_idx, va_idx)
    pb = safe_predict_proba(fit_with_warning(make_lr(), x_tr, y[tr_idx]), x_va)
    short = WORD_COUNTS[tr_idx] <= SPECIALIST_TRAIN_MAX_WORDS
    if np.unique(y[tr_idx][short]).size != K:
        raise ValueError("Not all 18 classes present in short training")
    st, sv = make_style_features(tr_idx, va_idx, short)
    xs_tr = hstack([x_tr[short], st], format="csr", dtype=np.float32)
    xs_va = hstack([x_va, sv], format="csr", dtype=np.float32)
    ps = safe_predict_proba(fit_with_warning(make_lr(), xs_tr, y[tr_idx][short]), xs_va)
    return pb, ps


def sparse_expert(tr_idx, va_idx=None, external=None, dense=False, mass=EXTERNAL_MASS):
    docs = [train_text[i] for i in tr_idx]
    labs = y[tr_idx].copy()
    n_off = len(docs)
    if external is not None:
        docs += external[0]
        labs = np.concatenate([labs, external[1]])
    weights = np.ones(len(labs), dtype=np.float64)
    for c in range(K):
        official_mask = labs[:n_off] == c
        n = int(official_mask.sum())
        if not n:
            raise ValueError("Missing official class")
        ext_mask = labs[n_off:] == c
        m = int(ext_mask.sum())
        weights[:n_off][official_mask] = 1 / (n * (1 + mass if m else 1))
        if m:
            weights[n_off:][ext_mask] = mass / (m * (1 + mass))
    valid = test_text if va_idx is None else [train_text[i] for i in va_idx]
    blocks_tr, blocks_va = [], []
    for kind, weight in (("char", 1.0), ("masked", 0.5), ("word", 0.5)):
        vec = (TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000,
                               token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False,
                               sublinear_tf=True, dtype=np.float32)
               if kind == "word" else make_vectorizer(kind))
        a = [mask_content_words(t) for t in docs] if kind == "masked" else docs
        b = [mask_content_words(t) for t in valid] if kind == "masked" else valid
        blocks_tr.append(vec.fit_transform(a) * weight)
        blocks_va.append(vec.transform(b) * weight)
    scaler = StandardScaler()
    a = scaler.fit_transform(np.vstack([style_features(t) for t in docs]))
    b = scaler.transform(np.vstack([style_features(t) for t in valid]))
    blocks_tr.append(csr_matrix(normalize(np.clip(a, -5, 5)) * 0.5))
    blocks_va.append(csr_matrix(normalize(np.clip(b, -5, 5)) * 0.5))
    if dense:
        for name, values in DENSE_TRAIN.items():
            train_values = values[tr_idx]
            if external is not None:
                train_values = np.concatenate([train_values, EXTERNAL_VIEWS[name]], axis=0)
            scaler = StandardScaler().fit(values[tr_idx])
            w = FEATURE_WEIGHTS[name]
            va_values = DENSE_TEST[name] if va_idx is None else values[va_idx]
            blocks_tr.append(csr_matrix(normalize(scaler.transform(train_values)).astype(np.float32) * w))
            blocks_va.append(csr_matrix(normalize(scaler.transform(va_values)).astype(np.float32) * w))
    a = hstack(blocks_tr, format="csr", dtype=np.float32)
    b = hstack(blocks_va, format="csr", dtype=np.float32)
    weights *= n_off / weights.sum()
    clf = LogisticRegression(C=8, solver="lbfgs", max_iter=1000)
    fit_with_warning(clf, a, labs, sample_weight=weights)
    return safe_predict_proba(clf, b)


def inner_oof_base_probabilities(tr_idx):
    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    oof_b = np.full((len(tr_idx), K), np.nan)
    oof_s = np.full((len(tr_idx), K), np.nan)
    for fold, (a, b) in enumerate(GroupKFold(n_splits=INNER_SPLITS).split(
            np.zeros(len(tr_idx)), y[tr_idx], groups[tr_idx]), 1):
        print(f"    Inner OOF {fold}/{INNER_SPLITS}", flush=True)
        oof_b[b], oof_s[b] = base_and_specialist(tr_idx[a], tr_idx[b])
        gc.collect()
    assert np.isfinite(oof_b).all() and np.isfinite(oof_s).all()
    return oof_b, oof_s


def meta_fit(tr_idx, p_base_oof, p_spec_oof):
    short = WORD_COUNTS[tr_idx] <= BLEND_MAX_WORDS
    if np.unique(y[tr_idx][short]).size != K:
        raise ValueError("Not all 18 classes present in short meta training")
    meta_x = make_meta_features(p_base_oof[short], p_spec_oof[short], WORD_COUNTS[tr_idx][short])
    model = LogisticRegression(C=META_C, class_weight="balanced", solver="lbfgs", max_iter=800)
    fit_with_warning(model, meta_x, y[tr_idx][short])
    return model


def classic_component(tr_idx, va_idx=None):
    """V47 최종 확률. va_idx=None이면 테스트 예측 (tr_idx는 전체 train이어야 함)."""
    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    if va_idx is None:
        assert len(tr_idx) == N_TRAIN
    counts = TEST_WORD_COUNTS if va_idx is None else WORD_COUNTS[va_idx]
    print("[classic] inner OOF stacker", flush=True)
    ob, ospec = inner_oof_base_probabilities(tr_idx)
    stacker = meta_fit(tr_idx, ob, ospec)
    print("[classic] base + specialist", flush=True)
    pb, ps = base_and_specialist(tr_idx, va_idx)
    short = counts <= BLEND_MAX_WORDS
    p = pb.copy()
    p[short] = 0.5 * pb[short] + 0.5 * ps[short]
    if short.any():
        pm = safe_predict_proba(stacker, make_meta_features(pb[short], ps[short], counts[short]))
        p[short] = 0.85 * p[short] + 0.15 * pm
    print("[classic] harvest dense expert", flush=True)
    d05 = sparse_expert(tr_idx, va_idx, EXTERNAL, dense=True, mass=0.5)
    out = 0.5 * p + 0.5 * d05
    assert np.isfinite(out).all()
    return out


# 9. pool_sgd 구성 요소 [NEW]
HV_CHAR = HashingVectorizer(analyzer="char", ngram_range=(2, 5), n_features=2 ** 20,
                            alternate_sign=False, norm=None, lowercase=False, dtype=np.float32)
HV_WORD = HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=2 ** 19,
                            token_pattern=r"(?u)\b\w+\b|[^\w\s]", alternate_sign=False,
                            norm=None, lowercase=False, dtype=np.float32)
HV_MASK = HashingVectorizer(tokenizer=str.split, token_pattern=None, ngram_range=(2, 4),
                            n_features=2 ** 18, alternate_sign=False, norm=None,
                            lowercase=False, dtype=np.float32)


def hashed_features(texts):
    blocks = []
    for hv, w, docs in ((HV_CHAR, 1.0, texts), (HV_WORD, 0.5, texts),
                        (HV_MASK, 0.5, [mask_content_words(t) for t in texts])):
        x = hv.transform(docs).tocsr()
        x.data = np.log1p(x.data)          # sublinear tf
        blocks.append(normalize(x) * w)
    return hstack(blocks, format="csr", dtype=np.float32)


def hashed_in_chunks(texts, chunk=SGD_CHUNK):
    return [hashed_features(texts[s:s + chunk]) for s in range(0, len(texts), chunk)]


POOL_TEXTS = POOL["text"].tolist()
POOL_Y = POOL["y"].to_numpy()
POOL_W = POOL["w"].to_numpy()
if SUBMISSION_MODE in {"blend9010", "modern010", "modern015"}:
    print("Hashing pool features...", flush=True)
    POOL_X_CHUNKS = hashed_in_chunks(POOL_TEXTS)
    TRAIN_X = vstack(hashed_in_chunks(train_text), format="csr")
    print("Pool chunks:", len(POOL_X_CHUNKS), "| train hashed:", TRAIN_X.shape, flush=True)
else:
    POOL_X_CHUNKS, TRAIN_X = [], None


def pool_sgd_component(tr_idx, eval_texts):
    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    labels = np.concatenate([POOL_Y, y[tr_idx]])
    src = np.concatenate([POOL_W, np.full(len(tr_idx), SGD_TRAIN_WEIGHT)])
    w = balanced_weights(labels, src)
    w_pool, w_tr = w[:len(POOL_Y)], w[len(POOL_Y):]
    if not POOL_X_CHUNKS or TRAIN_X is None:
        raise RuntimeError("Pool hash features were not initialized")
    offsets = np.cumsum([0] + [c.shape[0] for c in POOL_X_CHUNKS])
    clf = SGDClassifier(loss="log_loss", alpha=SGD_ALPHA, random_state=SEED, n_jobs=2)
    rng = np.random.RandomState(SEED)
    for ep in range(SGD_EPOCHS):
        # train.csv 행을 매 epoch 섞어서 모든 풀 청크에 고르게 분산
        tr_perm = rng.permutation(len(tr_idx))
        tr_parts = np.array_split(tr_perm, len(POOL_X_CHUNKS))
        for ci in rng.permutation(len(POOL_X_CHUNKS)):
            lo, hi = offsets[ci], offsets[ci + 1]
            part = tr_parts[ci]
            X = vstack([POOL_X_CHUNKS[ci], TRAIN_X[tr_idx[part]]], format="csr")
            yy = np.concatenate([POOL_Y[lo:hi], y[tr_idx[part]]])
            ww = np.concatenate([w_pool[lo:hi], w_tr[part]])
            clf.partial_fit(X, yy, classes=np.arange(K), sample_weight=ww)
        print(f"[pool_sgd] epoch {ep + 1}/{SGD_EPOCHS} done", flush=True)
    probs = np.vstack([clf.predict_proba(x) for x in hashed_in_chunks(eval_texts)])
    assert probs.shape == (len(eval_texts), K) and np.isfinite(probs).all()
    return probs


# 10. 블렌딩 (온도는 NLL로, 가중치는 balanced accuracy로)
def temper(p, t):
    lp = np.log(np.clip(p, 1e-9, 1.0)) / t
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def nll(p, yy):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(yy)), yy], 1e-9, 1.0))))


def simplex_grid(n, step):
    units = int(round(1 / step))
    for combo in itertools.product(range(units + 1), repeat=n - 1):
        if sum(combo) <= units:
            yield tuple(c / units for c in combo) + ((units - sum(combo)) / units,)


def search_blend(comps, yy):
    names = list(comps)
    temps = {n: min(TEMPERATURE_GRID, key=lambda t: nll(temper(comps[n], t), yy)) for n in names}
    tp = {n: temper(comps[n], temps[n]) for n in names}
    for n in names:
        print(f"  {n:<11} BA={balanced_accuracy_score(yy, comps[n].argmax(1)):.4f} "
              f"T={temps[n]} NLL={nll(tp[n], yy):.4f}")
    best = None
    for w in simplex_grid(len(names), WEIGHT_STEP):
        p = sum(wi * tp[n] for wi, n in zip(w, names))
        key = (round(balanced_accuracy_score(yy, p.argmax(1)), 4), -nll(p, yy))
        if best is None or key > best[0]:
            best = (key, w)
    (ba, neg_nll), w = best
    cfg = {"weights": {n: round(wi, 2) for n, wi in zip(names, w)},
           "temperatures": temps, "holdout_ba": ba, "holdout_nll": -neg_nll}
    print(f"  BEST blend BA={ba:.4f} NLL={-neg_nll:.4f} weights={cfg['weights']}")
    return cfg


def apply_blend(comps, cfg):
    """Never silently renormalize away unavailable models: it changes the experiment."""
    weights = {n: float(w) for n, w in cfg["weights"].items() if float(w) > 0}
    missing = sorted(set(weights) - set(comps))
    if missing:
        raise RuntimeError(f"Blend requires missing components: {missing}; select a valid config")
    if not weights:
        raise RuntimeError("Blend has no positive weights")
    total = sum(weights.values())
    p = sum((w / total) * temper(comps[n], cfg["temperatures"].get(n, 1.0))
            for n, w in weights.items())
    if not np.isfinite(p).all():
        raise ValueError("Blend produced nonfinite probabilities")
    return p / p.sum(axis=1, keepdims=True)


def load_blend_config():
    print("Blend config PINNED in code:", BLEND_CONFIG)
    return BLEND_CONFIG


# 11. 홀드아웃 평가 + 블렌드 탐색 (재실행 시 생략)
if RUN_HOLDOUT:
    print("\n========== HOLDOUT (30 prompts) ==========", flush=True)
    hold_texts = [train_text[i] for i in HOLD_IDX]
    hold_comps = {"classic": classic_component(FIT_IDX, HOLD_IDX)}
    if SUBMISSION_MODE in {"blend9010", "modern010", "modern015"}:
        hold_comps["pool_sgd"] = pool_sgd_component(FIT_IDX, hold_texts)
    if os.environ.get("NTL_ENABLE_EXTRA_FT", "0") == "1":
        for kind in FINETUNED:
            p = finetuned_holdout(kind)
            if p is not None:
                hold_comps[kind] = p
    yy = y[HOLD_IDX]
    current = apply_blend(hold_comps, load_blend_config())
    classic_only = hold_comps["classic"]
    print(f"  V47 classic-only BA={balanced_accuracy_score(yy, classic_only.argmax(1)):.4f}")
    print(f"  SELECTED {SUBMISSION_MODE} BA={balanced_accuracy_score(yy, current.argmax(1)):.4f}")
    np.savez(OUT_DIR / f"holdout_component_probs_{SUBMISSION_MODE}.npz", y=yy, **hold_comps)
    # No automatic selection from a repeatedly reused holdout.
    del hold_comps
    gc.collect()


# 12. 최종 제출
print("\n========== SUBMISSION ==========", flush=True)
ALL_IDX = np.arange(N_TRAIN)
test_comps = {"classic": classic_component(ALL_IDX, None)}
if SUBMISSION_MODE in {"blend9010", "modern010", "modern015"}:
    test_comps["pool_sgd"] = pool_sgd_component(ALL_IDX, test_text)
test_comps.update(FT_TEST)
cfg = load_blend_config()
assert set(test_comps) == {"classic", "pool_sgd", "modernbert"}, (
    "Missing submission components: " + repr(set(test_comps))
)
assert cfg["weights"] == {"classic": 0.81, "pool_sgd": 0.09, "modernbert": 0.10}
final = apply_blend(test_comps, cfg)
assert final.shape == (len(test_df), K) and np.isfinite(final).all()

pred = le.inverse_transform(final.argmax(1))
submission = pd.DataFrame({"id": test_df["id"].to_numpy(), "model": pred})
assert submission.id.is_unique and submission.model.isin(CLASSES).all()
submission.to_parquet(WORK_DIR / "submission.parquet", index=False)
submission.to_parquet(WORK_DIR / f"v56_{SUBMISSION_MODE}_submission.parquet", index=False)
# Champion comparison: no added model, pure original V47 predictions.
classic_pred = le.inverse_transform(test_comps["classic"].argmax(1))
pd.DataFrame({"id": test_df["id"].to_numpy(), "model": classic_pred}).to_parquet(
    OUT_DIR / "v47_classic_same_run.parquet", index=False)
print("Changed versus V47:", int(np.sum(pred != classic_pred)))

diag = pd.DataFrame({"id": test_df["id"].to_numpy(), "word_count": TEST_WORD_COUNTS,
                     "final_prediction": pred, "final_max_proba": final.max(1)})
for n, p in test_comps.items():
    diag[f"{n}_prediction"] = le.inverse_transform(p.argmax(1))
diag.to_csv(OUT_DIR / "prediction_diagnostics.csv", index=False)

print("[V56] Expected Stage3 ensemble: classic=.81, pool_sgd=.09, modernbert=.10")
print("[V56] stage3 checkpoint:", STAGE3_DIR)
print("[V56] submission file:", WORK_DIR / "submission.parquet")
print("Components:", list(test_comps), "| test rows:", len(test_df))
print("Prediction distribution:\n", submission.model.value_counts().to_string())
print(submission.head(10).to_string(index=False))
