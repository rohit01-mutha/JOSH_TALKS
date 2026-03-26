"""
=============================================================================
Question 3: Hindi Spelling Classifier
Josh Talks | AI Researcher Intern - Speech & Audio
=============================================================================

Classifies ~1,77,000 unique words from the Hindi transcription dataset as:
  - correct_spelling
  - incorrect_spelling

Each word also gets a confidence score: high / medium / low

OUTPUT FILES:
  q3_classified_words.csv   — full word list with label + confidence + reason
  q3_summary.txt            — counts and analysis

USAGE:
    pip install pandas tqdm
    python q3_spelling_classifier.py
=============================================================================
"""

import re
import csv
import unicodedata
import pandas as pd
import sys
pass #tqdm
from typing import Tuple

# Windows console sometimes uses cp1252; ensure UTF-8 so Hindi reasons don't crash printing.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFICATION RULES
# Each rule returns (label, confidence, reason) or None if rule doesn't apply.
# Rules are checked in priority order — first match wins.
# ─────────────────────────────────────────────────────────────────────────────

# ── Rule helpers ──────────────────────────────────────────────────────────

def has_devanagari(w): return bool(re.search(r'[\u0900-\u097F]', w))
def has_latin(w):      return bool(re.search(r'[a-zA-Z]', w))
def has_digit(w):      return bool(re.search(r'\d', w))

PUNCT_CHARS = set('।॥.,?!;:\'\"()[]{}—–-…')
def has_punct(w):      return any(c in PUNCT_CHARS for c in w)

# ── Rule 1: Pure punctuation token ────────────────────────────────────────
def rule_pure_punct(w):
    if all(c in PUNCT_CHARS or c in ' \t' for c in w):
        return ("incorrect_spelling", "high",
                "Pure punctuation token — not a word at all")
    return None

# ── Rule 2: Punctuation attached to word (transcription artifact) ─────────
def rule_punct_attached(w):
    if has_devanagari(w) and has_punct(w):
        # Check if removing all punct leaves a valid Devanagari word
        clean = re.sub(r'[।॥.,?!;:\'\"\(\)\[\]{}\-–—…]', '', w).strip()
        if clean and has_devanagari(clean):
            return ("incorrect_spelling", "high",
                    f"Punctuation attached to word — e.g. '{w}' should be '{clean}'")
    return None

# ── Rule 3: Multiple words joined by comma ────────────────────────────────
def rule_multi_word_comma(w):
    if ',' in w and w.count(',') >= 1:
        parts = [p.strip() for p in w.split(',') if p.strip()]
        if len(parts) >= 2 and all(has_devanagari(p) for p in parts):
            return ("incorrect_spelling", "high",
                    "Multiple words joined by comma — ASR output not split into segments")
    return None

# ── Rule 4: Ellipsis / trailing dots (disfluency artifact) ────────────────
def rule_ellipsis(w):
    if '..' in w or '…' in w:
        return ("incorrect_spelling", "high",
                "Contains ellipsis — disfluency marker incorrectly merged into word")
    return None

# ── Rule 5: Digit-only token ──────────────────────────────────────────────
def rule_digit_only(w):
    if re.match(r'^\d+$', w):
        # Digits can be correct spellings (e.g., years, phone numbers, already-normalized number tokens).
        return ("correct_spelling", "medium",
                "Digit-only token — acceptable as correct spelling in ASR output")
    return None

# ── Rule 6b: Numeric-looking tokens (years / ranges / decimals / comma-separated) ──────
def rule_numeric_like(w):
    """
    Treat common numeric formats as correct spelling tokens.
    Examples: 10,001,000 | 2.5 | 1:30 | 2013-14 | 28-29 | 6:00
    """
    # Normalize common quoting/bracketing artifacts.
    tok = w.strip().strip('\"\'‘’“”')
    # If no digits in any script, don't apply.
    if not re.search(r'\d', tok):
        return None
    # Allow digits plus typical numeric separators.
    if re.fullmatch(r'[\d.,:/\-]+', tok):
        return ("correct_spelling", "low",
                "Numeric-like token (digits + separators) — treat as correct")
    return None

# ── Rule 6c: Latin-only tokens (English code-switching) ──────────────
def rule_latin_only(w):
    """
    Latin-only tokens are valid English spellings inside code-switched ASR output.
    """
    if has_latin(w) and not has_devanagari(w):
        if not has_punct(w):
            return ("correct_spelling", "medium",
                    "Latin-only token (English / code-switching) — treat as correct")
    return None

# ── Rule 19: Devanagari letters with attached digits (e.g. "आईडिया0") ────────────
def rule_devanagari_with_digits(w):
    if not has_devanagari(w):
        return None
    if not re.search(r'\d', w):
        return None
    if has_latin(w):
        return None

    # Allow danda/standard punctuation at the edges but not inside.
    tok = w.strip().strip('\"\'‘’“”')
    tok = tok.strip('।॥.,?!;:')

    if re.fullmatch(r'[\u0900-\u097F0-9०-९]+', tok):
        return ("correct_spelling", "low",
                "Devanagari letters with attached digits — accept as correct token")
    return None

# ── Rule 20: Digits with optional danda/period/comma (e.g. '500।', '2021,') ─────────
def rule_digits_with_edge_punct(w):
    tok = w.strip().strip('\"\'‘’“”')
    if re.fullmatch(r'[0-9०-९]+[।॥.,]?', tok):
        return ("correct_spelling", "low",
                "Digits with trailing punctuation — treat as correct token")
    return None

# ── Rule 6: Runon / word repeated without space ───────────────────────────
def rule_runon(w):
    if len(w) < 6 or has_punct(w):
        return None
    # Check if word is a repeat of itself (e.g. बिल्कुलबिल्कुल)
    for split in range(2, len(w) - 1):
        part = w[:split]
        if len(part) >= 2 and w == part * (len(w) // len(part)) and len(w) % len(part) == 0:
            return ("incorrect_spelling", "high",
                    f"Word repeated without space: '{part}' × {len(w)//len(part)}")
    return None

# ── Rule 7: Trailing/leading hyphen (incomplete word) ─────────────────────
def rule_dangling_hyphen(w):
    if (w.startswith('-') or w.endswith('-')) and has_devanagari(w):
        return ("incorrect_spelling", "high",
                "Dangling hyphen — incomplete word or transcription cutoff")
    return None

# ── Rule 8: Valid Hindi reduplication X-X ─────────────────────────────────
# e.g. अलग-अलग, कभी-कभी, धीरे-धीरे — these are correct
VALID_REDUPLICATION_CACHE = set()
def rule_valid_reduplication(w):
    if '-' not in w:
        return None
    parts = w.split('-')
    if len(parts) == 2 and parts[0] == parts[1] and len(parts[0]) >= 2 and has_devanagari(parts[0]):
        VALID_REDUPLICATION_CACHE.add(w)
        return ("correct_spelling", "high",
                "Valid Hindi reduplication pattern (X-X) e.g. अलग-अलग")
    return None

# ── Rule 9: Valid hyphenated compound (X-Y where both parts are real) ──────
# e.g. राम-राम, दो-चार — treat as correct if both parts are Devanagari
def rule_hyphenated_compound(w):
    if '-' not in w:
        return None
    parts = w.split('-')
    if len(parts) == 2:
        p0 = re.sub(r'[^\\u0900-\\u097F]', '', parts[0])
        p1 = re.sub(r'[^\\u0900-\\u097F]', '', parts[1])
        if len(parts[0]) >= 2 and len(parts[1]) >= 2 and has_devanagari(parts[0]) and has_devanagari(parts[1]):
            return ("correct_spelling", "medium",
                    "Hyphenated compound word — both parts are valid Devanagari")
    return None

# ── Rule 10: English loanword in Devanagari (ऑ signal) ───────────────────
# Per guideline: Devanagari transcription of English = correct spelling
def rule_devanagari_english_loanword(w):
    if 'ऑ' in w and has_devanagari(w) and not has_punct(w):
        return ("correct_spelling", "high",
                "Devanagari-transliterated English loanword (ऑ vowel) — correct per transcription guideline")
    return None

# ── Rule 11: Unicode normalization check ──────────────────────────────────
# Devanagari has canonical forms — check NFC vs NFKC equivalence
def rule_unicode_normalization(w):
    nfc = unicodedata.normalize('NFC', w)
    if nfc != w and has_devanagari(w) and not has_punct(w):
        return ("incorrect_spelling", "medium",
                f"Non-NFC Unicode form — canonical form is '{nfc}'")
    return None

# ── Rule 12: Mixed script (Devanagari + Latin in same token) ──────────────
def rule_mixed_script(w):
    if has_devanagari(w) and has_latin(w):
        return ("incorrect_spelling", "high",
                "Mixed Devanagari and Latin script in single token — transcription error")
    return None

# ── Rule 13: Lone non-Devanagari single char ──────────────────────────────
def rule_lone_char(w):
    if len(w) == 1 and not has_devanagari(w):
        return ("incorrect_spelling", "high",
                "Single non-Devanagari character — stray punctuation or encoding artifact")
    return None

# ── Rule 14: Very long word (>25 chars) without punctuation ───────────────
# Could be a concatenation error
def rule_very_long(w):
    if len(w) > 25 and not has_punct(w) and has_devanagari(w):
        return ("incorrect_spelling", "medium",
                f"Unusually long word ({len(w)} chars) — possible concatenation error")
    return None

# ── Rule 15: Common known-correct Hindi words (high-freq stopwords) ────────
# These are unambiguously correct — fast-path them
KNOWN_CORRECT = {
    'है','तो','में','जी','हैं','भी','के','नहीं','कि','वो','और','से','जो','हो',
    'मतलब','हां','हम','की','एक','ही','का','आप','को','ये','था','बहुत','मैं',
    'कुछ','अच्छा','हाँ','होता','जैसे','क्या','ना','फिर','कर','लोग','कोई',
    'हम्म','बिल्कुल','बात','पर','थे','अगर','पे','ऐसा','या','मुझे','लिए',
    'वाला','रहा','उसने','उसकी','उसका','उनके','यहाँ','वहाँ','इसलिए','तरह',
    'साथ','बाद','पहले','अभी','सब','खुद','दिन','समय','काम','बार','घर','जब',
    'तब','यह','वह','इस','उस','हुआ','होना','करना','जाना','आना','देना','लेना',
    'हुई','हुए','होती','होते','करते','जाते','आते','देते','मिला','मिली',
}
def rule_known_correct(w):
    if w in KNOWN_CORRECT:
        return ("correct_spelling", "high",
                "High-frequency Hindi function word — unambiguously correct")
    return None

# ── Rule 16: Default — pure Devanagari word, no error signals ─────────────
def rule_default_devanagari(w):
    if has_devanagari(w) and not has_punct(w) and not has_latin(w) and not has_digit(w):
        # Short words (1-3 chars) are usually correct particles/pronouns
        if len(w) <= 3:
            return ("correct_spelling", "high",
                    "Short Devanagari particle/pronoun — correct")
        # Medium words with no error signals
        if len(w) <= 15:
            return ("correct_spelling", "medium",
                    "Devanagari word with no detectable error signals")
        # Longer words — less certain
        return ("correct_spelling", "low",
                "Long Devanagari word — no error signals but complex morphology")
    return None

# ── Rule 17: Catch-all ────────────────────────────────────────────────────
def rule_catchall(w):
    return ("incorrect_spelling", "low",
            "Does not match any known correct pattern")


# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────

RULES = [
    rule_pure_punct,
    rule_lone_char,
    rule_digit_only,
    rule_numeric_like,
    rule_latin_only,
    rule_digits_with_edge_punct,
    rule_devanagari_with_digits,
    rule_multi_word_comma,
    rule_ellipsis,
    rule_punct_attached,
    rule_runon,
    rule_dangling_hyphen,
    rule_mixed_script,
    rule_unicode_normalization,
    rule_known_correct,
    rule_valid_reduplication,
    rule_devanagari_english_loanword,
    rule_hyphenated_compound,
    rule_very_long,
    rule_default_devanagari,
    rule_catchall,
]

def classify_word(w: str) -> Tuple[str, str, str]:
    """
    Apply rules in order, return first match.
    Returns (label, confidence, reason).
    """
    for rule in RULES:
        result = rule(w)
        if result is not None:
            return result
    return ("incorrect_spelling", "low", "Unclassified")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN: Load, classify, save
# ─────────────────────────────────────────────────────────────────────────────

print("Loading word list...")
words = []
with open('C:\\Users\\mutha\\OneDrive\\Documents\\Desktop\\Josh_Talks\\q3\\Unique Words Data - Sheet1.csv', encoding='utf-8') as f:
#with open('/mnt/user-data/uploads/Unique_Words_Data_-_Sheet1.csv', encoding='utf-8') as f:
    reader = csv.reader(f)
    next(reader)  # skip header
    for row in reader:
        if row:
            w = row[0].strip().strip('\r')
            if w:
                words.append(w)

print(f"Total words: {len(words)}")

print("Classifying...")
results = []
for w in words:
    label, conf, reason = classify_word(w)
    results.append({
        "word": w,
        "label": label,
        "confidence": conf,
        "reason": reason,
    })

df = pd.DataFrame(results)

# ── Stats ──────────────────────────────────────────────────────────────────
correct   = df[df['label'] == 'correct_spelling']
incorrect = df[df['label'] == 'incorrect_spelling']

print(f"\n{'='*60}")
print(f"RESULTS")
print(f"{'='*60}")
print(f"Total words classified : {len(df)}")
print(f"Correct spelling       : {len(correct)}  ({100*len(correct)/len(df):.1f}%)")
print(f"Incorrect spelling     : {len(incorrect)}  ({100*len(incorrect)/len(df):.1f}%)")

print(f"\nConfidence breakdown (correct):")
for conf in ['high','medium','low']:
    n = len(correct[correct['confidence']==conf])
    print(f"  {conf:8s}: {n}")

print(f"\nConfidence breakdown (incorrect):")
for conf in ['high','medium','low']:
    n = len(incorrect[incorrect['confidence']==conf])
    print(f"  {conf:8s}: {n}")

print(f"\nTop error reasons:")
print(df[df['label']=='incorrect_spelling']['reason'].value_counts().head(10).to_string())

# ── Save full output ──────────────────────────────────────────────────────
df.to_csv("q3_classified_words.csv", index=False, encoding='utf-8-sig')
print(f"\nSaved: q3_classified_words.csv")

# ── Save summary ──────────────────────────────────────────────────────────
with open("q3_summary.txt", "w", encoding='utf-8') as f:
    f.write(f"Total words: {len(df)}\n")
    f.write(f"Correct: {len(correct)}\n")
    f.write(f"Incorrect: {len(incorrect)}\n")
    f.write(f"\nConfidence (correct): high={len(correct[correct.confidence=='high'])} "
            f"medium={len(correct[correct.confidence=='medium'])} "
            f"low={len(correct[correct.confidence=='low'])}\n")

# ── Low confidence sample for Part C ──────────────────────────────────────
low_conf = df[df['confidence'] == 'low'].sample(min(50, len(df[df['confidence']=='low'])), random_state=42)
low_conf.to_csv("q3_low_confidence_sample.csv", index=False, encoding='utf-8-sig')
print(f"Saved: q3_low_confidence_sample.csv ({len(low_conf)} words for manual review)")

print("\nDone.")
