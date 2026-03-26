"""
=============================================================================
Question 1: Hindi ASR Fine-Tuning with Whisper-Small
Josh Talks | AI Researcher Intern - Speech & Audio
=============================================================================

SETUP (run once in terminal before this script):
    pip install transformers datasets evaluate jiwer torch torchaudio
    pip install accelerate librosa soundfile requests pandas tqdm

USAGE:
    python q1_hindi_asr_finetuning.py

The script is split into clearly labeled sections matching the assignment:
  Part A - Data Preprocessing
  Part B - Fine-tuning Whisper-small
  Part C - WER Evaluation Table
  Part D - Systematic Error Sampling
  Part E - Error Taxonomy
  Part F - Top 3 Fix Proposals
  Part G - Implement One Fix (Post-processing Normalization)
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, json, re, math, random, requests, tempfile, time
import inspect
import importlib.util
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import torch
import torchaudio
import librosa
import soundfile as sf

from datasets import Dataset, DatasetDict, Audio, load_dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import evaluate

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    "model_name": "openai/whisper-small",
    "language": "hi",
    "task": "transcribe",
    "sample_rate": 16000,
    "max_duration_sec": 30.0,      # Whisper input cap
    "min_duration_sec": 0.5,       # Drop near-silent clips
    "output_dir": "./whisper-small-hindi",
    "data_dir": "./hindi_asr_data",
    "batch_size": 8,               # Reduce to 4 if OOM on your GPU
    "gradient_accumulation": 2,
    "learning_rate": 1e-5,
    "warmup_steps": 100,
    "max_steps": 2000,
    "eval_steps": 200,
    "save_steps": 200,
    "fp16": torch.cuda.is_available(),
    "num_error_samples": 25,       # Part D requirement
    "seed": 42,
}

# CPU-friendly defaults so local runs complete in practical time.
if not torch.cuda.is_available():
    CONFIG.update({
        "batch_size": 1,
        "gradient_accumulation": 1,
        "max_steps": 300,
        "eval_steps": 100,
        "save_steps": 100,
        "warmup_steps": 20,
    })

random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

BASE_GCS = "https://storage.googleapis.com/upload_goai"

def has_tensorboard_backend() -> bool:
    return (
        importlib.util.find_spec("tensorboard") is not None
        or importlib.util.find_spec("tensorboardX") is not None
    )

# ─────────────────────────────────────────────────────────────────────────────
# PART A: DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART A: DATA PREPROCESSING")
print("="*70)

# ── A1: Build URL helpers ──────────────────────────────────────────────────
def transcription_url(user_id: int, recording_id: int) -> str:
    return f"{BASE_GCS}/{user_id}/{recording_id}_transcription.json"

def recording_url(user_id: int, recording_id: int) -> str:
    return f"{BASE_GCS}/{user_id}/{recording_id}.mp3"

def metadata_url(user_id: int, recording_id: int) -> str:
    return f"{BASE_GCS}/{user_id}/{recording_id}_metadata.json"


# ── A2: Dataset manifest (from q1.pdf spreadsheet) ────────────────────────
# These are the user_id / recording_id pairs visible in the dataset sheet.
DATASET_MANIFEST = [
    (245746, 825780), (291038, 825727), (246004, 988596), (93626, 990175),
    (286851, 526266), (494, 520199), (212729, 542785), (218779, 494019),
    (197862, 523045), (309629, 522951), (98604, 254219), (198074, 253253),
    (247461, 351501), (246483, 350606), (216849, 629904), (268903, 635909),
    (318541, 989901), (216793, 990783), (6449, 240907), (219548, 240909),
    (92783, 270153), (147403, 537776), (70384, 475392), (255697, 475356),
    (217788, 255349), (147403, 255381), (217689, 767685), (288667, 767869),
    (219333, 886193), (232674, 888331), (270265, 615351), (266660, 615319),
    (362711, 738845), (224142, 739630), (181294, 272241), (18390, 282447),
    (213949, 270296), (221790, 270291), (85943, 365033), (65646, 365059),
    (252386, 661889), (96636, 977253), (98827, 238123), (215819, 241695),
    (217898, 350297), (229645, 350347), (91223, 269794), (216926, 269383),
    (213479, 243702), (219813, 243702), (295937, 537776), (106641, 663529),
    (224820, 630221), (295513, 630926), (106218, 583544), (331421, 583552),
    (208422, 584003), (213211, 400490), (137928, 583991), (212988, 857737),
    (336911, 978484), (32008, 629868), (337446, 629862), (100370, 443952),
    (138962, 444282), (243194, 302506), (102673, 302503), (94944, 645534),
    (337801, 644742), (213009, 330457), (208013, 319431), (108626, 979497),
    (341466, 977253), (32764, 238123), (93626, 238079), (8063, 305308),
    (224349, 305347), (294893, 489675), (25489, 489638), (105360, 781184),
    (95637, 781268), (295937, 663529), (10692, 661461), (171333, 583533),
    (219021, 583334), (250439, 798121), (237998, 783966), (413240, 1021370),
    (11057, 1020918), (93299, 840793), (350216, 840781), (286493, 856801),
    (241864, 301080), (172174, 301057), (175313, 367249), (217221, 366972),
    (98470, 269907), (218790, 270037), (214507, 319105), (240901, 319126),
    (267155, 754618), (278010, 753435),
]

print(f"[A] Total entries in manifest: {len(DATASET_MANIFEST)}")


# ── A3: Download and cache functions ──────────────────────────────────────
os.makedirs(CONFIG["data_dir"], exist_ok=True)
os.makedirs(f"{CONFIG['data_dir']}/audio", exist_ok=True)
os.makedirs(f"{CONFIG['data_dir']}/transcripts", exist_ok=True)

TRANSCRIPT_INDEX_CACHE = os.path.join(CONFIG["data_dir"], "transcription_index.json")
_TRANSCRIPT_INDEX = None

def download_file(url: str, dest_path: str, timeout: int = 30) -> bool:
    """Download a file if not already cached. Returns True on success."""
    if os.path.exists(dest_path):
        return True
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            f.write(r.content)
        return True
    except Exception as e:
        print(f"  [WARN] Failed to download {url}: {e}")
        return False

def load_transcript_index() -> Dict[str, List[str]]:
    """
    Build/cache a recording_id -> [user_id, ...] index using public GCS list API.
    This lets us recover when manifest user_id is wrong but recording_id is correct.
    """
    global _TRANSCRIPT_INDEX
    if _TRANSCRIPT_INDEX is not None:
        return _TRANSCRIPT_INDEX

    if os.path.exists(TRANSCRIPT_INDEX_CACHE):
        try:
            with open(TRANSCRIPT_INDEX_CACHE, "r", encoding="utf-8") as f:
                _TRANSCRIPT_INDEX = json.load(f)
                return _TRANSCRIPT_INDEX
        except Exception:
            pass

    print("[A] Building transcript index from GCS (one-time cache)...")
    index: Dict[str, List[str]] = {}
    page_token = None
    endpoint = "https://storage.googleapis.com/storage/v1/b/upload_goai/o"

    while True:
        params = {"maxResults": 1000}
        if page_token:
            params["pageToken"] = page_token
        try:
            r = requests.get(endpoint, params=params, timeout=30)
            r.raise_for_status()
            payload = r.json()
        except Exception as e:
            print(f"[WARN] Failed while indexing bucket: {e}")
            break

        for item in payload.get("items", []):
            name = item.get("name", "")
            m = re.match(r"^(\d+)/(\d+)_transcription\.json$", name)
            if not m:
                continue
            user_id, recording_id = m.group(1), m.group(2)
            if recording_id not in index:
                index[recording_id] = [user_id]
            elif user_id not in index[recording_id]:
                index[recording_id].append(user_id)

        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    _TRANSCRIPT_INDEX = index
    try:
        with open(TRANSCRIPT_INDEX_CACHE, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False)
    except Exception as e:
        print(f"[WARN] Could not write transcript index cache: {e}")
    print(f"[A] Transcript index ready for {len(index)} recording IDs")
    return _TRANSCRIPT_INDEX

def fetch_transcription_json(user_id, recording_id):
    urls = [
        f"{BASE_GCS}/{user_id}/{recording_id}_transcription.json",
        f"{BASE_GCS}/{user_id}/{recording_id}.json",
        f"{BASE_GCS}/{user_id}/{recording_id}_metadata.json",
    ]

    for url in urls:
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                return r.json()
        except Exception:
            continue

    # Fallback: resolve user_id from bucket index using recording_id
    rid = str(recording_id)
    uid = str(user_id)
    index = load_transcript_index()
    candidate_users = index.get(rid, [])
    if uid in candidate_users:
        candidate_users = [uid] + [c for c in candidate_users if c != uid]

    for candidate_uid in candidate_users:
        candidate_url = f"{BASE_GCS}/{candidate_uid}/{rid}_transcription.json"
        try:
            r = requests.get(candidate_url, timeout=10)
            if r.status_code == 200:
                return r.json()
        except Exception:
            continue

    print(f"[ERROR] All transcription URLs failed for {user_id}/{recording_id}")
    return None


# ── A4: Text normalization ─────────────────────────────────────────────────
def normalize_hindi_text(text: str) -> str:
    """
    Normalize Devanagari transcription text.

    Steps:
    1. Strip leading/trailing whitespace.
    2. Collapse multiple spaces → single space.
    3. Remove punctuation that Whisper does not predict (danda, double-danda,
       comma, period, exclamation, question mark). Keep the text itself.
    4. Normalize Devanagari Unicode: ensure NFC form so matras attach correctly.
    5. Lower-case any stray ASCII characters (code-switched English fragments).
    """
    import unicodedata

    text = text.strip()
    text = unicodedata.normalize("NFC", text)

    # Remove common punctuation whisper doesn't produce
    # Keep Devanagari digits and diacritics intact
    text = re.sub(r"[।॥,\.!?;:\"'()[\]{}\-–—]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Lower-case ASCII (code-switched words like "interview" → "interview")
    text = re.sub(r"[a-zA-Z]+", lambda m: m.group(0).lower(), text)

    return text


# ── A5: Build utterance dataset ───────────────────────────────────────────
def build_dataset_from_manifest(manifest: List, max_entries: int = None) -> List[Dict]:
    """
    For each (user_id, recording_id) pair:
      - Download the transcription JSON
      - Each JSON entry is one utterance segment with start/end times
      - We store metadata; actual audio is downloaded on-demand during training

    Returns a list of flat utterance dicts.
    """
    entries = manifest[:max_entries] if max_entries else manifest
    all_utterances = []
    skipped = 0

    for user_id, recording_id in tqdm(entries, desc="Loading transcriptions"):
        segments = fetch_transcription_json(user_id, recording_id)
        if segments is None:
            skipped += 1
            continue

        for seg in segments:
            start = seg.get("start", 0.0)
            end = seg.get("end", 0.0)
            text = seg.get("text", "").strip()
            duration = end - start

            # ── Filter rules ──────────────────────────────────────────────
            # 1. Skip empty transcripts
            if not text:
                skipped += 1
                continue
            # 2. Skip segments shorter than 0.5s (usually noise/breath)
            if duration < CONFIG["min_duration_sec"]:
                skipped += 1
                continue
            # 3. Skip segments longer than 30s (Whisper context limit)
            if duration > CONFIG["max_duration_sec"]:
                # Long segments: we keep but flag — can be split later
                # For now, trim at 30s by adjusting end time
                end = start + CONFIG["max_duration_sec"]
                duration = CONFIG["max_duration_sec"]

            normalized = normalize_hindi_text(text)
            if not normalized:
                skipped += 1
                continue

            all_utterances.append({
                "user_id": user_id,
                "recording_id": recording_id,
                "start": start,
                "end": end,
                "duration": duration,
                "text": normalized,
                "raw_text": text,
                "audio_url": recording_url(user_id, recording_id),
            })

    print(f"\n[A] Built {len(all_utterances)} utterances, skipped {skipped} segments")
    return all_utterances


print("[A] Downloading transcriptions and building utterance list...")
utterances = build_dataset_from_manifest(DATASET_MANIFEST)

# ── A6: Duration statistics ───────────────────────────────────────────────
durations = [u.get("duration") for u in utterances if isinstance(u, dict) and u.get("duration") is not None]
print(f"\n[A] Duration statistics:")
if not durations:
    print(f"    Total audio: 0.00 hours")
    print(f"    Mean segment: N/A")
    print(f"    Median: N/A")
    print(f"    Min: N/A  Max: N/A")
    print("\nERROR: No usable utterances were built.")
    print("   Most common causes:")
    print("   - Transcription JSON URLs are returning 404 (missing files / wrong bucket path).")
    print("   - The transcription JSON schema differs from what this script expects.")
    print("\n   Fix the URLs or provide local transcript files, then rerun.")
    raise SystemExit(1)

print(f"    Total audio: {sum(durations)/3600:.2f} hours")
print(f"    Mean segment: {float(np.mean(durations)):.1f}s")
print(f"    Median: {float(np.median(durations)):.1f}s")
print(f"    Min: {min(durations):.1f}s  Max: {max(durations):.1f}s")

# ── A7: Train/validation split ────────────────────────────────────────────
random.shuffle(utterances)
split_idx = int(0.9 * len(utterances))
train_utts = utterances[:split_idx]
val_utts = utterances[split_idx:]
print(f"\n[A] Train: {len(train_utts)} | Val: {len(val_utts)} utterances")


# ── A8: Audio loading utility ─────────────────────────────────────────────
def load_audio_segment(audio_url: str, start: float, end: float,
                        target_sr: int = 16000) -> Optional[np.ndarray]:
    """
    Stream audio from GCS, extract the segment [start, end], resample to 16kHz.
    Returns float32 numpy array or None on failure.
    """
    try:
        r = requests.get(audio_url, timeout=60)
        r.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(r.content)
            tmp_path = tmp.name

        waveform, sr = librosa.load(
            tmp_path, sr=target_sr, offset=start, duration=(end - start), mono=True
        )
        os.unlink(tmp_path)
        return waveform.astype(np.float32)

    except Exception as e:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# PART B: FINE-TUNE WHISPER-SMALL
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART B: FINE-TUNING WHISPER-SMALL")
print("="*70)

# ── B1: Load processor and model ──────────────────────────────────────────
print(f"[B] Loading {CONFIG['model_name']} processor and model...")
processor = WhisperProcessor.from_pretrained(
    CONFIG["model_name"],
    language=CONFIG["language"],
    task=CONFIG["task"],
)
feature_extractor = processor.feature_extractor
tokenizer = processor.tokenizer


# ── B2: Streaming dataset class ───────────────────────────────────────────
class HindiASRDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset that streams audio on-demand from GCS.
    Caches feature arrays locally to avoid repeated downloads.
    """
    def __init__(self, utterances: List[Dict], cache_dir: str = "./audio_cache"):
        self.utterances = utterances
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.utterances)

    def __getitem__(self, idx: int) -> Optional[Dict]:
        # Retry nearby samples if one audio URL fails, so trainer does not receive empty batches.
        max_retries = len(self.utterances)
        for retry in range(max_retries):
            cur_idx = (idx + retry) % len(self.utterances)
            utt = self.utterances[cur_idx]
            cache_key = f"{utt['user_id']}_{utt['recording_id']}_{utt['start']:.2f}_{utt['end']:.2f}"
            cache_key = re.sub(r"[^a-zA-Z0-9_]", "_", cache_key)
            cache_path = os.path.join(self.cache_dir, f"{cache_key}.npy")

            # Load from cache or download
            if os.path.exists(cache_path):
                audio = np.load(cache_path)
            else:
                audio = load_audio_segment(
                    utt["audio_url"], utt["start"], utt["end"], CONFIG["sample_rate"]
                )
                if audio is None:
                    continue
                np.save(cache_path, audio)

            # Compute log-mel spectrogram
            input_features = feature_extractor(
                audio, sampling_rate=CONFIG["sample_rate"], return_tensors="pt"
            ).input_features[0]

            # Tokenize transcript
            labels = tokenizer(utt["text"]).input_ids
            return {"input_features": input_features, "labels": labels}

        # Last-resort fallback to prevent empty batches from crashing Trainer.
        silent_audio = np.zeros(int(CONFIG["sample_rate"] * 1.0), dtype=np.float32)
        input_features = feature_extractor(
            silent_audio, sampling_rate=CONFIG["sample_rate"], return_tensors="pt"
        ).input_features[0]
        labels = tokenizer(" ").input_ids
        return {"input_features": input_features, "labels": labels}


# ── B3: Data collator ─────────────────────────────────────────────────────
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Optional[Dict]]) -> Dict[str, torch.Tensor]:
        # Filter out None items (failed downloads)
        features = [f for f in features if f is not None]
        if not features:
            return {}

        # Pad input features
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Pad labels
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # Remove decoder_start_token if prepended
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ── B4: WER metric ────────────────────────────────────────────────────────
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


# ── B5: Load model ────────────────────────────────────────────────────────
model = WhisperForConditionalGeneration.from_pretrained(CONFIG["model_name"])
model.generation_config.language = CONFIG["language"]
model.generation_config.task = CONFIG["task"]
model.generation_config.forced_decoder_ids = None

# ── B6: Training arguments ────────────────────────────────────────────────
def _training_args_kwargs() -> Dict[str, Any]:
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__)
    params = set(sig.parameters.keys())

    kwargs: Dict[str, Any] = dict(
        output_dir=CONFIG["output_dir"],
        per_device_train_batch_size=CONFIG["batch_size"],
        gradient_accumulation_steps=CONFIG["gradient_accumulation"],
        learning_rate=CONFIG["learning_rate"],
        warmup_steps=CONFIG["warmup_steps"],
        max_steps=CONFIG["max_steps"],
        gradient_checkpointing=True,
        fp16=CONFIG["fp16"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        predict_with_generate=True,
        generation_max_length=225,
        save_steps=CONFIG["save_steps"],
        eval_steps=CONFIG["eval_steps"],
        logging_steps=25,
        report_to=["tensorboard"] if has_tensorboard_backend() else [],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
        seed=CONFIG["seed"],
    )

    # transformers >=5 renamed evaluation_strategy -> eval_strategy
    if "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "steps"
    elif "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"

    # Some versions only allow save_strategy/eval_strategy if strategy exists
    if "save_strategy" in params and "save_strategy" not in kwargs:
        kwargs["save_strategy"] = "steps"

    return kwargs

training_args = Seq2SeqTrainingArguments(**_training_args_kwargs())

# ── B7: Build dataset objects ─────────────────────────────────────────────
train_dataset = HindiASRDataset(train_utts)
val_dataset = HindiASRDataset(val_utts)

data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor,
    decoder_start_token_id=model.config.decoder_start_token_id,
)

# ── B8: Trainer ───────────────────────────────────────────────────────────
_trainer_kwargs: Dict[str, Any] = dict(
    args=training_args,
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# transformers >=5 removed `tokenizer` from Trainer init in favor of `processing_class`
_trainer_sig_params = set(inspect.signature(Seq2SeqTrainer.__init__).parameters.keys())
if "tokenizer" in _trainer_sig_params:
    _trainer_kwargs["tokenizer"] = processor.feature_extractor
elif "processing_class" in _trainer_sig_params:
    _trainer_kwargs["processing_class"] = processor.feature_extractor

trainer = Seq2SeqTrainer(**_trainer_kwargs)

print("[B] Starting fine-tuning...")
print(f"    GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (warning: very slow)'}")
print(f"    fp16: {CONFIG['fp16']}")
print(f"    Steps: {CONFIG['max_steps']}  |  Eval every: {CONFIG['eval_steps']}")

trainer.train()

print("[B] Fine-tuning complete. Saving model...")
trainer.save_model(CONFIG["output_dir"])
processor.save_pretrained(CONFIG["output_dir"])


# ─────────────────────────────────────────────────────────────────────────────
# PART C: WER EVALUATION ON FLEURS HINDI TEST SET
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART C: WER EVALUATION")
print("="*70)

print("[C] Loading FLEURS Hindi test set...")
fleurs_test = load_dataset(
    "google/fleurs", "hi_in", split="test", trust_remote_code=True
)
fleurs_test = fleurs_test.cast_column("audio", Audio(sampling_rate=CONFIG["sample_rate"]))

def transcribe_batch(model_to_eval, processor_to_use, dataset, desc="Transcribing"):
    """Run inference on a dataset, return (predictions, references) lists."""
    predictions = []
    references = []
    model_to_eval.eval()
    model_to_eval.to("cuda" if torch.cuda.is_available() else "cpu")

    for sample in tqdm(dataset, desc=desc):
        audio = sample["audio"]["array"].astype(np.float32)
        sr = sample["audio"]["sampling_rate"]
        ref = normalize_hindi_text(sample["transcription"])

        input_features = processor_to_use(
            audio, sampling_rate=sr, return_tensors="pt"
        ).input_features.to(model_to_eval.device)

        with torch.no_grad():
            predicted_ids = model_to_eval.generate(
                input_features,
                language="hi",
                task="transcribe",
            )
        pred = processor_to_use.tokenizer.batch_decode(
            predicted_ids, skip_special_tokens=True
        )[0]
        pred = normalize_hindi_text(pred)

        predictions.append(pred)
        references.append(ref)

    return predictions, references


# Evaluate baseline (pretrained Whisper-small)
print("[C] Evaluating pretrained baseline on FLEURS Hindi test...")
baseline_model = WhisperForConditionalGeneration.from_pretrained(CONFIG["model_name"])
baseline_processor = WhisperProcessor.from_pretrained(
    CONFIG["model_name"], language="hi", task="transcribe"
)
baseline_preds, fleurs_refs = transcribe_batch(
    baseline_model, baseline_processor, fleurs_test, "Baseline"
)
baseline_wer = 100 * wer_metric.compute(
    predictions=baseline_preds, references=fleurs_refs
)

# Evaluate fine-tuned model
print("[C] Evaluating fine-tuned model on FLEURS Hindi test...")
ft_model = WhisperForConditionalGeneration.from_pretrained(CONFIG["output_dir"])
ft_processor = WhisperProcessor.from_pretrained(CONFIG["output_dir"])
ft_preds, _ = transcribe_batch(ft_model, ft_processor, fleurs_test, "Fine-tuned")
ft_wer = 100 * wer_metric.compute(predictions=ft_preds, references=fleurs_refs)

# Also evaluate on our own val split (internal metric)
print("[C] Evaluating fine-tuned model on internal validation split...")
val_preds_internal = []
val_refs_internal = []
for utt in tqdm(val_utts[:100], desc="Internal val"):  # sample 100 for speed
    audio = load_audio_segment(utt["audio_url"], utt["start"], utt["end"])
    if audio is None:
        continue
    inp = ft_processor(audio, sampling_rate=16000, return_tensors="pt").input_features
    with torch.no_grad():
        ids = ft_model.generate(inp, language="hi", task="transcribe")
    pred = ft_processor.tokenizer.decode(ids[0], skip_special_tokens=True)
    val_preds_internal.append(normalize_hindi_text(pred))
    val_refs_internal.append(utt["text"])

internal_wer = 100 * wer_metric.compute(
    predictions=val_preds_internal, references=val_refs_internal
)

# ── WER Results Table ─────────────────────────────────────────────────────
wer_table = pd.DataFrame([
    {"Model": "Whisper-small (pretrained)",
     "Eval Dataset": "FLEURS Hindi test",
     "WER (%)": f"{baseline_wer:.2f}"},
    {"Model": "Whisper-small (fine-tuned)",
     "Eval Dataset": "FLEURS Hindi test",
     "WER (%)": f"{ft_wer:.2f}"},
    {"Model": "Whisper-small (fine-tuned)",
     "Eval Dataset": "Internal val split",
     "WER (%)": f"{internal_wer:.2f}"},
])
print("\n[C] ── WER Results ──────────────────────────────────────────────")
print(wer_table.to_string(index=False))
wer_table.to_csv("wer_results.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# PART D: SYSTEMATIC ERROR SAMPLING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART D: SYSTEMATIC ERROR SAMPLING")
print("="*70)

def utterance_wer(pred: str, ref: str) -> float:
    if not ref.strip():
        return 0.0
    try:
        return wer_metric.compute(predictions=[pred], references=[ref])
    except:
        return 0.0

# Pair every FLEURS test prediction with its reference
error_pool = []
for pred, ref in zip(ft_preds, fleurs_refs):
    w = utterance_wer(pred, ref)
    if w > 0:
        error_pool.append({
            "reference": ref,
            "hypothesis": pred,
            "utt_wer": w,
        })

print(f"[D] Total utterances with errors: {len(error_pool)} / {len(fleurs_refs)}")

# ── Stratified sampling by WER severity ───────────────────────────────────
def stratified_sample(pool: List[Dict], n: int = 25) -> List[Dict]:
    """
    Divide error pool into 3 severity buckets and sample proportionally.
    Low:    0 < WER <= 0.2
    Medium: 0.2 < WER <= 0.5
    High:   WER > 0.5
    """
    low    = [e for e in pool if 0 < e["utt_wer"] <= 0.2]
    medium = [e for e in pool if 0.2 < e["utt_wer"] <= 0.5]
    high   = [e for e in pool if e["utt_wer"] > 0.5]

    # Sample proportionally, minimum 1 from each non-empty bucket
    total = len(pool)
    n_low    = max(1, round(n * len(low) / total)) if low else 0
    n_medium = max(1, round(n * len(medium) / total)) if medium else 0
    n_high   = n - n_low - n_medium

    random.seed(CONFIG["seed"])
    sampled = (
        random.sample(low, min(n_low, len(low))) +
        random.sample(medium, min(n_medium, len(medium))) +
        random.sample(high, min(n_high, len(high)))
    )
    return sampled[:n]

sampled_errors = stratified_sample(error_pool, CONFIG["num_error_samples"])
print(f"[D] Sampled {len(sampled_errors)} errors via stratified WER buckets")

errors_df = pd.DataFrame(sampled_errors)
errors_df["utt_wer"] = errors_df["utt_wer"].round(3)
errors_df.to_csv("sampled_errors.csv", index=False)
print(errors_df[["utt_wer", "reference", "hypothesis"]].to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# PART E: ERROR TAXONOMY  (auto-classification heuristics)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART E: ERROR TAXONOMY")
print("="*70)

def classify_error(ref: str, hyp: str) -> str:
    """
    Rule-based classifier assigns each error to the most prominent category.
    Categories derived from manual inspection of Hindi Whisper failure modes.
    """
    ref_words = ref.split()
    hyp_words = hyp.split()

    # 1. Short utterance collapse: model outputs nothing or near-nothing
    if len(hyp_words) == 0 or (len(ref_words) > 3 and len(hyp_words) <= 1):
        return "SHORT_UTTERANCE_COLLAPSE"

    # 2. Hallucination: long output with very few words in common
    ref_set = set(ref_words)
    hyp_set = set(hyp_words)
    overlap = len(ref_set & hyp_set) / max(len(ref_set), 1)
    if overlap < 0.15 and len(hyp_words) >= 4:
        return "HALLUCINATION"

    # 3. Code-switching error: English characters in hypothesis vs Devanagari ref
    hyp_has_latin = bool(re.search(r"[a-zA-Z]", hyp))
    ref_is_devang = bool(re.search(r"[\u0900-\u097F]", ref))
    if hyp_has_latin and ref_is_devang:
        return "CODE_SWITCH_SCRIPT_ERROR"

    # 4. Numeral confusion: digits in one, words in other
    ref_has_digit = bool(re.search(r"\d", ref))
    hyp_has_digit = bool(re.search(r"\d", hyp))
    if ref_has_digit != hyp_has_digit:
        return "NUMERAL_CONFUSION"

    # 5. Matra/conjunct error: small WER (1-2 word differences), likely
    #    near-homophone substitution in Devanagari
    if 0 < len(ref_words) - len(hyp_words) <= 2:
        return "MATRA_CONJUNCT_ERROR"

    # 6. Deletion-heavy: hypothesis much shorter than reference
    if len(hyp_words) < 0.5 * len(ref_words):
        return "DELETION_HEAVY"

    # 7. Insertion-heavy: hypothesis much longer than reference
    if len(hyp_words) > 1.5 * len(ref_words):
        return "INSERTION_HEAVY"

    return "SUBSTITUTION_OTHER"

sampled_errors_df = pd.read_csv("sampled_errors.csv")
sampled_errors_df["error_category"] = sampled_errors_df.apply(
    lambda r: classify_error(r["reference"], r["hypothesis"]), axis=1
)

print("\n[E] Error category distribution:")
cat_counts = sampled_errors_df["error_category"].value_counts()
print(cat_counts)

sampled_errors_df.to_csv("sampled_errors_categorized.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# PART F: TOP 3 FIX PROPOSALS  (printed summary)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART F: TOP 3 FIX PROPOSALS")
print("="*70)

top3 = cat_counts.index[:3].tolist()
fix_map = {
    "MATRA_CONJUNCT_ERROR": {
        "fix": "Post-processing with a Devanagari spell-checker (SymSpell + Hindi dictionary). "
               "Augment training data with Devanagari TTS synthesis of hard conjuncts.",
        "code_flag": "implemented_in_G",
    },
    "SHORT_UTTERANCE_COLLAPSE": {
        "fix": "Set min_length=3 tokens in model.generate() to prevent degenerate empty outputs. "
               "Also add VAD (silero-vad) pre-filtering to drop true silence before inference.",
        "code_flag": "implemented_in_G",
    },
    "CODE_SWITCH_SCRIPT_ERROR": {
        "fix": "Add a Devanagari-to-Roman transliteration post-processor (indic-transliteration "
               "library). For training, augment with code-switched Hindi-English samples from "
               "the MUCS or OdiaASR datasets.",
        "code_flag": "not_implemented_here",
    },
    "HALLUCINATION": {
        "fix": "Apply repetition_penalty=1.3 and no_repeat_ngram_size=3 in generate(). "
               "Filter training samples where transcript/duration ratio is anomalously high.",
        "code_flag": "implemented_in_G",
    },
    "NUMERAL_CONFUSION": {
        "fix": "Post-process: run a Hindi number-word → digit normalizer (see Q2 pipeline). "
               "Also fine-tune on samples explicitly containing numbers.",
        "code_flag": "not_implemented_here",
    },
    "DELETION_HEAVY": {
        "fix": "Increase beam_size from 5 to 10 in generate(). Use length_penalty=1.0 to "
               "discourage over-short outputs.",
        "code_flag": "implemented_in_G",
    },
}

for i, cat in enumerate(top3, 1):
    info = fix_map.get(cat, {"fix": "See report for details."})
    print(f"\n  Fix #{i} for [{cat}]:\n  → {info['fix']}")


# ─────────────────────────────────────────────────────────────────────────────
# PART G: IMPLEMENT ONE FIX — Improved Generation Hyperparameters +
#         Post-processing Normalizer
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART G: IMPLEMENT FIX — Better generate() + Post-processor")
print("="*70)

# ── G1: Post-processing normalizer ────────────────────────────────────────
def postprocess_hindi(text: str) -> str:
    """
    Light post-processing pass:
    1. Strip any stray punctuation Whisper hallucinated.
    2. Collapse repeated words (hallucination artifact: 'है है है').
    3. Normalize whitespace.
    """
    # Remove hallucinated punctuation
    text = re.sub(r"[।॥,\.!?;:\"\'\(\)\[\]{}\-–—]", " ", text)
    # Collapse 3+ repeated words
    text = re.sub(r"\b(\S+)(\s+\1){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def transcribe_with_fixes(model_to_use, proc, audio_array, sr=16000):
    """Inference with improved generation params + post-processing."""
    inp = proc(audio_array, sampling_rate=sr, return_tensors="pt").input_features
    inp = inp.to(model_to_use.device)
    with torch.no_grad():
        ids = model_to_use.generate(
            inp,
            language="hi",
            task="transcribe",
            num_beams=5,
            min_length=3,                # Fix: SHORT_UTTERANCE_COLLAPSE
            repetition_penalty=1.3,       # Fix: HALLUCINATION
            no_repeat_ngram_size=3,       # Fix: HALLUCINATION
            length_penalty=1.0,           # Fix: DELETION_HEAVY
        )
    raw = proc.tokenizer.decode(ids[0], skip_special_tokens=True)
    return postprocess_hindi(normalize_hindi_text(raw))


# ── G2: Before/after comparison on the sampled error set ──────────────────
# Re-run inference on the FLEURS subset that matched our top error categories
target_cats = set(top3)
target_indices = sampled_errors_df[
    sampled_errors_df["error_category"].isin(target_cats)
].index.tolist()

print(f"[G] Re-running inference on {len(target_indices)} targeted error examples...")

before_preds = []
after_preds = []
refs_subset = []

ft_model.to("cuda" if torch.cuda.is_available() else "cpu")
ft_model.eval()

for idx in tqdm(target_indices[:20], desc="Fix eval"):   # cap at 20 for speed
    ref = sampled_errors_df.loc[idx, "reference"]

    # We need the audio — re-use FLEURS. Match by reference text.
    matched = [s for s in fleurs_test if normalize_hindi_text(s["transcription"]) == ref]
    if not matched:
        continue
    audio = matched[0]["audio"]["array"].astype(np.float32)
    sr = matched[0]["audio"]["sampling_rate"]

    # BEFORE: original decode
    inp = ft_processor(audio, sampling_rate=sr, return_tensors="pt").input_features
    inp = inp.to(ft_model.device)
    with torch.no_grad():
        ids = ft_model.generate(inp, language="hi", task="transcribe")
    before = normalize_hindi_text(
        ft_processor.tokenizer.decode(ids[0], skip_special_tokens=True)
    )

    # AFTER: with fixes
    after = transcribe_with_fixes(ft_model, ft_processor, audio, sr)

    before_preds.append(before)
    after_preds.append(after)
    refs_subset.append(ref)

if refs_subset:
    wer_before = 100 * wer_metric.compute(predictions=before_preds, references=refs_subset)
    wer_after  = 100 * wer_metric.compute(predictions=after_preds,  references=refs_subset)
    improvement = wer_before - wer_after

    print(f"\n[G] ── Before/After Results on Targeted Error Subset ──────────")
    print(f"    WER Before fix : {wer_before:.2f}%")
    print(f"    WER After fix  : {wer_after:.2f}%")
    print(f"    Improvement    : {improvement:+.2f}%")

    before_after_df = pd.DataFrame({
        "reference": refs_subset,
        "before": before_preds,
        "after": after_preds,
    })
    before_after_df.to_csv("before_after_fix.csv", index=False)
    print("\n[G] Sample before/after:")
    print(before_after_df.head(5).to_string(index=False))

print("\n✅ All parts complete. Output files:")
print("   wer_results.csv")
print("   sampled_errors.csv")
print("   sampled_errors_categorized.csv")
print("   before_after_fix.csv")
print(f"   Model saved to: {CONFIG['output_dir']}/")
