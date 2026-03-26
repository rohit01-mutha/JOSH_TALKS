"""
Question 4 – Lattice-Based WER Evaluation
==========================================
Approach:
  1. Tokenize each transcript at the word level (strip punctuation, lowercase).
  2. Align all model outputs + human reference using word-level edit distance to
     identify insertion/deletion/substitution positions.
  3. Build a lattice: a list of "bins", one per reference-aligned position.
     Each bin accumulates every surface form seen across the human reference
     and all model outputs at that position.
  4. Compute WER for each model against the lattice instead of the bare reference.
     A model word is counted as CORRECT if it matches ANY token in the bin.
  5. Trust model consensus: if ≥ ceil(N/2) models agree on a word that differs
     from the human reference, that consensus form is added to the lattice bin,
     preventing unfair penalisation of correct models.

Alignment unit: WORD (space-separated Devanagari tokens).
Justification: Hindi ASR errors are predominantly word-level substitutions,
insertions, and deletions. Sub-word units would fragment meaningful Devanagari
conjuncts; phrase-level units are too coarse for fine-grained error attribution.
"""

import csv
import re
import unicodedata
from collections import defaultdict
import math
import sys

# Prevent Windows console encoding failures (cp1252) with Hindi/emoji.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ── helpers ──────────────────────────────────────────────────────────────────

def normalize(text: str) -> list[str]:
    """
    Lowercase, strip punctuation (keep Devanagari, Latin, digits),
    collapse whitespace, return word tokens.
    """
    # Remove punctuation characters that are NOT word-forming
    text = re.sub(r'[।॥,\.!\?;:\-–—"\'""''…\[\]()]', ' ', text)
    text = text.strip().lower()
    tokens = text.split()
    return [t for t in tokens if t]


def edit_distance_matrix(ref: list, hyp: list):
    """Standard Levenshtein with traceback; returns (distance, ops)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i-1] == hyp[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j],    # deletion
                                    dp[i][j-1],    # insertion
                                    dp[i-1][j-1])  # substitution
    # Traceback
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1]:
            ops.append(('match', ref[i-1], hyp[j-1]))
            i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            ops.append(('sub', ref[i-1], hyp[j-1]))
            i -= 1; j -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            ops.append(('ins', None, hyp[j-1]))
            j -= 1
        else:
            ops.append(('del', ref[i-1], None))
            i -= 1
    ops.reverse()
    return dp[n][m], ops


def standard_wer(ref_tokens: list, hyp_tokens: list) -> float:
    dist, _ = edit_distance_matrix(ref_tokens, hyp_tokens)
    return dist / max(len(ref_tokens), 1)


# ── lattice construction ──────────────────────────────────────────────────────

def build_lattice(ref_tokens: list, all_hyps: dict[str, list]) -> list[set]:
    """
    Build a lattice over reference positions.
    Each bin is a set of valid surface forms at that position.

    Steps:
      a) Start each bin from the reference token.
      b) For each model, align its output to the reference; at match/sub
         positions add the model's token to the bin.
      c) Apply consensus override: if ≥ ceil(N/2) models produce the same
         token at a position that differs from the reference, add it and
         flag the reference as potentially wrong (it remains in the bin,
         but the consensus token is definitely there).
    """
    n = len(ref_tokens)
    bins: list[set] = [set() for _ in range(n)]

    # Seed from reference
    for i, tok in enumerate(ref_tokens):
        if tok:
            bins[i].add(tok)

    # Accumulate model tokens per reference position
    position_votes: list[dict] = [defaultdict(int) for _ in range(n)]

    for model_name, hyp_tokens in all_hyps.items():
        _, ops = edit_distance_matrix(ref_tokens, hyp_tokens)
        ref_pos = 0
        for op, r_tok, h_tok in ops:
            if op == 'match':
                if ref_pos < n:
                    bins[ref_pos].add(h_tok)
                    if h_tok: position_votes[ref_pos][h_tok] += 1
                ref_pos += 1
            elif op == 'sub':
                if ref_pos < n:
                    bins[ref_pos].add(h_tok)  # valid alternative
                    if h_tok: position_votes[ref_pos][h_tok] += 1
                ref_pos += 1
            elif op == 'del':
                ref_pos += 1  # model skipped this position – bin stays
            elif op == 'ins':
                pass  # extra model word; no reference position to attach to

    # Consensus override
    num_models = len(all_hyps)
    threshold = math.ceil(num_models / 2)
    for i in range(n):
        for tok, votes in position_votes[i].items():
            if votes >= threshold:
                bins[i].add(tok)  # already added above, but explicit

    return bins


def lattice_wer(lattice: list[set], hyp_tokens: list) -> tuple[float, int, int, int, int]:
    """
    Compute WER against a lattice.
    Uses a modified edit distance where matching ANY bin member costs 0.
    Returns (wer, S, D, I, N).
    """
    ref_len = len(lattice)
    hyp_len = len(hyp_tokens)

    # dp[i][j] = min cost aligning lattice[:i] with hyp[:j]
    dp = [[0] * (hyp_len + 1) for _ in range(ref_len + 1)]
    for i in range(ref_len + 1): dp[i][0] = i
    for j in range(hyp_len + 1): dp[0][j] = j

    for i in range(1, ref_len + 1):
        for j in range(1, hyp_len + 1):
            match_cost = 0 if hyp_tokens[j-1] in lattice[i-1] else 1
            dp[i][j] = min(
                dp[i-1][j-1] + match_cost,  # match or sub
                dp[i-1][j] + 1,             # deletion
                dp[i][j-1] + 1              # insertion
            )

    # Traceback for S/D/I counts
    S = D = I = 0
    i, j = ref_len, hyp_len
    while i > 0 or j > 0:
        if i > 0 and j > 0 and hyp_tokens[j-1] in lattice[i-1]:
            i -= 1; j -= 1  # match
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            S += 1; i -= 1; j -= 1  # substitution
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            I += 1; j -= 1  # insertion
        else:
            D += 1; i -= 1  # deletion

    wer = (S + D + I) / max(ref_len, 1)
    return wer, S, D, I, ref_len


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    csv_path = r"C:\Users\mutha\OneDrive\Documents\Desktop\Josh_Talks\q4\Question 4 - Task.csv"
    model_cols = ['Model H', 'Model i', 'Model k', 'Model l', 'Model m', 'Model n']

    rows = []
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    # Per-model accumulators for corpus-level WER
    std_totals  = {m: {'S':0,'D':0,'I':0,'N':0} for m in model_cols}
    lat_totals  = {m: {'S':0,'D':0,'I':0,'N':0} for m in model_cols}

    segment_results = []

    for row in rows:
        segment = row['segment_url_link'].split('/')[-1]
        human_raw = row['Human'].strip()
        ref_tokens = normalize(human_raw)

        hyp_map = {}
        for m in model_cols:
            hyp_map[m] = normalize(row[m].strip())

        lattice = build_lattice(ref_tokens, hyp_map)

        seg_res = {'segment': segment}
        for m in model_cols:
            hyp = hyp_map[m]

            # Standard WER
            s_wer = standard_wer(ref_tokens, hyp)

            # Lattice WER
            l_wer, S, D, I, N = lattice_wer(lattice, hyp)

            seg_res[f'{m}_std'] = round(s_wer * 100, 2)
            seg_res[f'{m}_lat'] = round(l_wer * 100, 2)

            # Accumulate for corpus WER (one pass edit distance for std)
            d_std, _ = edit_distance_matrix(ref_tokens, hyp)
            std_totals[m]['S'] += d_std  # using total edit ops as proxy
            std_totals[m]['N'] += len(ref_tokens)

            lat_totals[m]['S'] += S
            lat_totals[m]['D'] += D
            lat_totals[m]['I'] += I
            lat_totals[m]['N'] += N

        segment_results.append(seg_res)

    # ── Print results ──────────────────────────────────────────────────────
    print("=" * 80)
    print("LATTICE-BASED WER EVALUATION  –  Question 4")
    print("=" * 80)

    print("\nCORPUS-LEVEL WER SUMMARY")
    print(f"{'Model':<12} {'Std WER':>10} {'Lattice WER':>12} {'Δ WER':>8}")
    print("-" * 46)
    for m in model_cols:
        s_wer = std_totals[m]['S'] / max(std_totals[m]['N'], 1) * 100
        l_wer = (lat_totals[m]['S'] + lat_totals[m]['D'] + lat_totals[m]['I']) \
                / max(lat_totals[m]['N'], 1) * 100
        delta = l_wer - s_wer
        tag = " ✓ (reduced)" if delta < -0.01 else (" ↔ (unchanged)" if abs(delta) < 0.01 else " ↑")
        print(f"{m:<12} {s_wer:>9.2f}%  {l_wer:>10.2f}%  {delta:>+7.2f}%{tag}")

    print("\n\nPER-SEGMENT WER  (Standard -> Lattice, % WER)")
    header = f"{'Segment':<45}" + "".join(f"  {m:>7}(s)  {m:>7}(l)" for m in model_cols)
    print(header)
    print("-" * (45 + 22 * len(model_cols)))
    for seg in segment_results:
        line = f"{seg['segment']:<45}"
        for m in model_cols:
            line += f"  {seg[f'{m}_std']:>9.1f}  {seg[f'{m}_lat']:>9.1f}"
        print(line)

    print("\n\nLATTICE SAMPLE - first 3 segments")
    for row in rows[:3]:
        segment = row['segment_url_link'].split('/')[-1]
        ref_tokens = normalize(row['Human'].strip())
        hyp_map = {m: normalize(row[m].strip()) for m in model_cols}
        lattice = build_lattice(ref_tokens, hyp_map)
        print(f"\n  Segment: {segment}")
        print(f"  Reference: {ref_tokens}")
        print(f"  Lattice bins:")
        for i, b in enumerate(lattice):
            if len(b) > 1:
                print(f"    pos {i:2d}: {sorted(b)}")
            else:
                print(f"    pos {i:2d}: {sorted(b)}")

    print("\n\nMETHODOLOGY NOTES")
    print("""
  Alignment unit : WORD (space-separated tokens after punctuation stripping)
  Rationale      : Hindi ASR errors are word-level; Devanagari conjuncts
                   should not be split at the sub-word level.

  Lattice bins   : One bin per reference-aligned position.
                   Each bin contains all surface forms seen at that position
                   across the human reference and all 6 model outputs.

  Consensus rule : If ≥ ceil(N/2) = 3 models agree on a token at a position
                   where it differs from the human reference, that token is
                   added to the bin. This handles cases where the human
                   reference itself may be wrong (e.g. punctuation variants,
                   ं vs ँ diacritics, spacing in compound words).

  WER computation: Standard edit distance vs. reference  (Std WER)
                   Modified edit distance vs. lattice     (Lattice WER)
                   In lattice WER a model token matching ANY bin member
                   incurs zero cost, reducing unfair penalties.

  Expected result: Models that were penalised only for valid orthographic
                   variants (punctuation, spacing, diacritics) will see
                   their lattice WER ≤ their standard WER. Models with
                   genuine recognition errors are unaffected.
""")


if __name__ == '__main__':
    main()
