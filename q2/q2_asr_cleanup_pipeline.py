"""
=============================================================================
Question 2: Hindi ASR Cleanup Pipeline
Josh Talks | AI Researcher Intern - Speech & Audio
=============================================================================

Two operations:
  Part A - Hindi number word → digit normalization
  Part B - English word detection and tagging

USAGE:
    python q2_asr_cleanup_pipeline.py

No GPU required. Pure Python + optional requests for loading real ASR data.

DEPENDENCIES:
    pip install requests pandas tqdm
=============================================================================
"""

import re
import json
import requests
import pandas as pd
from tqdm import tqdm
from typing import List, Tuple, Optional, Dict, Set
from pathlib import Path
import sys

# Ensure Hindi/unicode prints don't crash on Windows consoles (cp1252).
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ─────────────────────────────────────────────────────────────────────────────
# PART A: HINDI NUMBER NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

# ── A1: Core number vocabulary ────────────────────────────────────────────

# Units 1–19 (irregular in Hindi)
UNITS = {
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5,
    "छह": 6, "छः": 6, "छ": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15,
    "सोलह": 16, "सत्रह": 17, "अठारह": 18, "उन्नीस": 19,
}

# Tens 20–90 (Hindi has unique words for each)
TENS = {
    "बीस": 20, "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24,
    "पच्चीस": 25, "छब्बीस": 26, "सत्ताईस": 27, "अट्ठाईस": 28, "उनतीस": 29,
    "तीस": 30, "इकतीस": 31, "बत्तीस": 32, "तैंतीस": 33, "चौंतीस": 34,
    "पैंतीस": 35, "छत्तीस": 36, "सैंतीस": 37, "अड़तीस": 38, "उनचालीस": 39,
    "चालीस": 40, "इकतालीस": 41, "बयालीस": 42, "तैंतालीस": 43, "चवालीस": 44,
    "पैंतालीस": 45, "छियालीस": 46, "सैंतालीस": 47, "अड़तालीस": 48, "उनचास": 49,
    "पचास": 50, "इक्यावन": 51, "बावन": 52, "तिरपन": 53, "चौवन": 54,
    "पचपन": 55, "छप्पन": 56, "सत्तावन": 57, "अट्ठावन": 58, "उनसठ": 59,
    "साठ": 60, "इकसठ": 61, "बासठ": 62, "तिरसठ": 63, "चौंसठ": 64,
    "पैंसठ": 65, "छियासठ": 66, "सड़सठ": 67, "अड़सठ": 68, "उनहत्तर": 69,
    "सत्तर": 70, "इकहत्तर": 71, "बहत्तर": 72, "तिहत्तर": 73, "चौहत्तर": 74,
    "पचहत्तर": 75, "छिहत्तर": 76, "सतहत्तर": 77, "अठहत्तर": 78, "उन्यासी": 79,
    "अस्सी": 80, "इक्यासी": 81, "बयासी": 82, "तिरासी": 83, "चौरासी": 84,
    "पचासी": 85, "छियासी": 86, "सत्तासी": 87, "अट्ठासी": 88, "नवासी": 89,
    "नब्बे": 90, "इक्यानवे": 91, "बानवे": 92, "तिरानवे": 93, "चौरानवे": 94,
    "पचानवे": 95, "छियानवे": 96, "सत्तानवे": 97, "अट्ठानवे": 98, "निन्यानवे": 99,
}

# Scale words
SCALES = {
    "सौ": 100,
    "हज़ार": 1000, "हजार": 1000,
    "लाख": 100000,
    "करोड़": 10000000, "करोड": 10000000,
}

# Zero
ZERO = {"शून्य": 0, "जीरो": 0}

# All number words combined (for span detection)
ALL_NUMBER_WORDS = {**UNITS, **TENS, **SCALES, **ZERO}

# ── A2: Idiom / fixed-phrase blocklist ────────────────────────────────────
# These are phrases where number words carry idiomatic meaning and should NOT
# be converted to digits. Conversion would change the meaning or read unnaturally.

IDIOM_PATTERNS = [
    # "do-chaar" type: vague small quantities used idiomatically
    r"दो[\s\-–]चार",          # दो-चार बातें = "a few things"
    r"तीन[\s\-–]चार",         # तीन-चार दिन = "a few days" (approximate)
    r"पाँच[\s\-–]सात",        # पाँच-सात मिनट (approximate range)
    r"चार[\s\-–]पाँच",
    r"दस[\s\-–]बीस",          # दस-बीस रुपये (vague amount)
    r"सात[\s\-–]आठ",

    # Time expressions that read better as words
    r"(एक|दो|तीन|चार|पाँच|छह|सात|आठ|नौ|दस|ग्यारह|बारह) बजे",  # X बजे = X o'clock
    r"(एक|दो|तीन|चार|पाँच|छह|सात|आठ|नौ|दस|ग्यारह|बारह) बज",

    # Ordinal-like phrases
    r"एक बार",         # एक बार = once / one time
    r"दो बार",         # दो बार = twice
    r"तीन बार",        # तीन बार = three times

    # Common proverbs / idioms
    r"एक और एक",       # 1+1 idiom
    r"नौ दो ग्यारह",   # नौ दो ग्यारह होना = to flee/escape (idiom)
    r"सात समंदर",      # सात समंदर पार = across seven seas (idiom)
    r"चार चाँद",       # चार चाँद लगाना = to add glory (idiom)
    r"दो टूक",         # दो टूक = straightforward (idiom)
    r"तीन तिकड़म",     # तीन तिकड़म = tricks/scheming (idiom)
]

IDIOM_REGEX = re.compile("|".join(f"({p})" for p in IDIOM_PATTERNS))


# ── A3: Number word span parser ───────────────────────────────────────────

def parse_number_span(words: List[str]) -> Optional[Tuple[int, int]]:
    """
    Given a list of words, try to parse a number starting at index 0.
    Returns (numeric_value, words_consumed) or None if no number found.

    Hindi number grammar:
      number := [crore_part] [lakh_part] [hazaar_part] [sau_part] [remainder]
      crore_part  := N करोड़
      lakh_part   := N लाख
      hazaar_part := N हज़ार
      sau_part    := N सौ
      remainder   := tens_word | unit_word
    """
    if not words:
        return None

    total = 0
    i = 0
    found_any = False

    def peek_value(idx):
        """Return numeric value of words[idx] if it's a number word, else None."""
        if idx >= len(words):
            return None
        w = words[idx]
        if w in ZERO:
            return ZERO[w]
        if w in UNITS:
            return UNITS[w]
        if w in TENS:
            return TENS[w]
        return None

    # Process each scale in descending order
    for scale_word, scale_val in [
        ("करोड़", 10000000), ("करोड", 10000000),
        ("लाख", 100000),
        ("हज़ार", 1000), ("हजार", 1000),
        ("सौ", 100),
    ]:
        # Check if upcoming words are: [number_word(s)] scale_word
        # Collect multiplier for this scale
        multiplier = 0
        j = i
        # Try to read a number word(s) before the scale
        v = peek_value(j)
        if v is not None:
            multiplier = v
            j += 1
            # Check for compound multiplier (e.g. "तीन सौ" before "हज़ार" → 300)
            # Only for हज़ार and above: allow "N सौ M हज़ार"
            if scale_val >= 1000 and j < len(words) and words[j] == "सौ":
                j += 1
                found_any = True
                multiplier = multiplier * 100
                v2 = peek_value(j)
                if v2 is not None:
                    multiplier += v2
                    j += 1

        if j < len(words) and words[j] == scale_word:
            if multiplier == 0:
                multiplier = 1  # "सौ" alone = 100
            total += multiplier * scale_val
            i = j + 1
            found_any = True

    # Remainder: a tens or units word
    if i < len(words):
        v = peek_value(i)
        if v is not None:
            total += v
            i += 1
            found_any = True

    # Zero alone
    if not found_any and i < len(words) and words[i] in ZERO:
        return (0, 1)

    if found_any:
        return (total, i)
    return None


# ── A4: Main normalizer ───────────────────────────────────────────────────

def normalize_numbers(text: str) -> str:
    """
    Convert Hindi number words to digits in a text string.

    Strategy:
    1. Detect and protect idiom spans (mark them so they are not touched).
    2. Tokenize by whitespace.
    3. Greedily parse number spans using parse_number_span.
    4. Replace span with digit string.
    5. Restore protected idiom spans.
    """

    # Step 1: Protect idiom spans using placeholder tokens
    protected_spans = []
    def protect_idiom(m):
        placeholder = f"__IDIOM_{len(protected_spans)}__"
        protected_spans.append(m.group(0))
        return placeholder

    protected_text = IDIOM_REGEX.sub(protect_idiom, text)

    # Step 2: Tokenize (preserve punctuation as separate tokens)
    # Split on whitespace but keep tokens together
    tokens = protected_text.split()

    # Step 3: Greedy number span parsing
    result_tokens = []
    i = 0
    while i < len(tokens):
        # Try to parse a number starting here
        remaining = tokens[i:]
        parsed = parse_number_span(remaining)
        if parsed is not None:
            value, consumed = parsed
            result_tokens.append(str(value))
            i += consumed
        else:
            result_tokens.append(tokens[i])
            i += 1

    result = " ".join(result_tokens)

    # Step 4: Restore protected idiom spans
    for idx, original in enumerate(protected_spans):
        result = result.replace(f"__IDIOM_{idx}__", original)

    return result


# ── A5: Test examples ─────────────────────────────────────────────────────

def run_number_normalization_examples():
    print("\n" + "="*70)
    print("PART A: NUMBER NORMALIZATION - Examples")
    print("="*70)

    # Correct conversion examples
    correct_cases = [
        ("दो",                          "2",    "Simple unit"),
        ("दस",                          "10",   "Simple ten"),
        ("सौ",                          "100",  "Hundred alone"),
        ("पच्चीस",                       "25",   "Compound tens word"),
        ("तीन सौ चौवन",                  "354",  "Hundreds + tens"),
        ("एक हज़ार",                     "1000", "Thousands"),
        ("दो हज़ार पाँच सौ",             "2500", "Two thousand five hundred"),
        ("पाँच लाख",                    "500000", "Lakhs"),
        ("तीन करोड़ पचास लाख",          "35000000", "Crores + lakhs"),
        ("उसने बीस रुपये दिए",          "उसने 20 रुपये दिए", "In-sentence"),
        ("वहाँ पाँच सौ लोग थे",         "वहाँ 500 लोग थे",   "In-sentence"),
        ("मेरे पास तीन सौ चौवन किताबें हैं", "मेरे पास 354 किताबें हैं", "Full sentence"),
    ]

    print("\n-- Correct Conversions -------------------------------------------------")
    print(f"{'Input':<40} {'Expected':<20} {'Got':<20} {'OK/FAIL'}")
    print("-"*100)
    for inp, expected, label in correct_cases:
        got = normalize_numbers(inp)
        ok = "OK" if got == expected else "FAIL"
        print(f"{inp:<40} {expected:<20} {got:<20} {ok}  [{label}]")

    # Edge cases — idioms and judgment calls
    edge_cases = [
        (
            "दो-चार बातें करनी थीं",
            "दो-चार बातें करनी थीं",   # Should NOT convert
            "दो-चार = idiomatic 'a few things' - converting to '2-4' changes meaning"
        ),
        (
            "नौ दो ग्यारह हो गया",
            "नौ दो ग्यारह हो गया",     # Should NOT convert
            "नौ दो ग्यारह = idiom for 'fled/escaped' - digit conversion nonsensical"
        ),
        (
            "वो सात बजे आएगा",
            "वो सात बजे आएगा",         # Should NOT convert time expression
            "X बजे = 'X o'clock' - converting 'सात' to 7 reads unnatural in Hindi"
        ),
        (
            "एक बार फिर कोशिश करो",
            "एक बार फिर कोशिश करो",    # Should NOT convert
            "एक बार = 'once/one time' - idiomatic, not a count"
        ),
        (
            "तीन-चार दिन में आऊँगा",
            "तीन-चार दिन में आऊँगा",   # Approximate range, keep as-is
            "तीन-चार = vague range 'a few days' - digit conversion loses approximation"
        ),
        (
            "उसके पास तीन हज़ार पाँच सौ रुपये थे",
            "उसके पास 3500 रुपये थे",
            "Real amount - should convert"
        ),
    ]

    print("\n-- Edge Cases & Judgment Calls ------------------------------------------")
    for inp, expected, reasoning in edge_cases:
        got = normalize_numbers(inp)
        ok = "OK" if got == expected else "FAIL"
        print(f"\n  Input   : {inp}")
        print(f"  Expected: {expected}")
        print(f"  Got     : {got}  {ok}")
        print(f"  Reason  : {reasoning}")


# ─────────────────────────────────────────────────────────────────────────────
# PART B: ENGLISH WORD DETECTION
# ─────────────────────────────────────────────────────────────────────────────

# ── B1: Roman-script English detector ────────────────────────────────────
# Straightforward: any sequence of ASCII letters in a Hindi transcript is English.
# We exclude single letters used as abbreviations cautiously.

ROMAN_ENGLISH_PATTERN = re.compile(r"\b[a-zA-Z]{2,}\b")


# ── B2: Devanagari-transliterated English word dictionary ─────────────────
# These are common English words that appear in Hindi conversation
# transcribed in Devanagari per the guideline.
# Format: Devanagari_form -> English_original (for tagging context)
#
# Coverage strategy:
#   - Tech/digital terms most common in Josh Talks content (career advice, education)
#   - Body/health terms
#   - Common daily-use loanwords
#   - Media/entertainment terms

DEVANAGARI_ENGLISH_WORDS = {
    # Tech & digital
    "इंटरनेट": "internet", "इन्टरनेट": "internet",
    "कंप्यूटर": "computer", "कम्प्यूटर": "computer",
    "मोबाइल": "mobile", "फोन": "phone",
    "लैपटॉप": "laptop", "टैबलेट": "tablet",
    "ऐप": "app", "एप": "app",
    "वेबसाइट": "website", "ईमेल": "email",
    "सॉफ्टवेयर": "software", "हार्डवेयर": "hardware",
    "डिजिटल": "digital", "ऑनलाइन": "online",
    "ऑफलाइन": "offline", "डाउनलोड": "download",
    "अपलोड": "upload", "पासवर्ड": "password",
    "यूट्यूब": "youtube", "गूगल": "google",
    "व्हाट्सएप": "whatsapp", "इंस्टाग्राम": "instagram",
    "फेसबुक": "facebook", "ट्विटर": "twitter",
    "लिंक्डइन": "linkedin",

    # Career & education (very common in Josh Talks)
    "इंटरव्यू": "interview", "इंटर्व्यू": "interview",
    "जॉब": "job", "कंपनी": "company",
    "मैनेजर": "manager", "टीम": "team",
    "प्रोजेक्ट": "project", "प्रोजेक्ट": "project",
    "प्रेजेंटेशन": "presentation",
    "सर्टिफिकेट": "certificate", "डिग्री": "degree",
    "कॉलेज": "college", "यूनिवर्सिटी": "university",
    "स्कूल": "school", "क्लास": "class",
    "रिज्यूमे": "resume", "सीवी": "cv",
    "इंटर्नशिप": "internship", "फ्रीलांस": "freelance",
    "स्टार्टअप": "startup", "बिजनेस": "business",
    "ऑफिस": "office", "मीटिंग": "meeting",
    "प्रेजेंटेशन": "presentation", "रिपोर्ट": "report",
    "टारगेट": "target", "डेडलाइन": "deadline",
    "फीडबैक": "feedback", "अपडेट": "update",
    "बजट": "budget", "सैलरी": "salary",
    "प्रमोशन": "promotion", "ट्रेनिंग": "training",

    # Daily life
    "बस": "bus", "ट्रेन": "train", "मेट्रो": "metro",
    "होटल": "hotel", "रेस्टोरेंट": "restaurant",
    "शॉपिंग": "shopping", "मार्केट": "market",
    "बैंक": "bank", "एटीएम": "atm",
    "स्टेशन": "station", "एयरपोर्ट": "airport",
    "टिकट": "ticket", "बुकिंग": "booking",

    # Media & entertainment
    "मूवी": "movie", "फिल्म": "film",
    "सीरीज": "series", "वेब सीरीज": "web series",
    "चैनल": "channel", "वीडियो": "video",
    "पॉडकास्ट": "podcast", "कंटेंट": "content",
    "क्रिएटर": "creator", "इन्फ्लुएंसर": "influencer",

    # Common loanwords
    "टाइम": "time", "टाइमिंग": "timing",
    "प्रॉब्लम": "problem", "सॉल्यूशन": "solution",
    "चैलेंज": "challenge", "ऑप्शन": "option",
    "प्वाइंट": "point", "टॉपिक": "topic",
    "एक्सपीरियंस": "experience", "एक्सपर्ट": "expert",
    "सक्सेस": "success", "फेलियर": "failure",
    "मोटिवेशन": "motivation", "इंस्पिरेशन": "inspiration",
    "पॉजिटिव": "positive", "नेगेटिव": "negative",
    "नॉर्मल": "normal", "स्पेशल": "special",
    "इम्पोर्टेंट": "important", "सीरियस": "serious",
    "बेसिकली": "basically", "एक्चुअली": "actually",
    "ऑब्वियसली": "obviously", "डेफिनेटली": "definitely",
    "प्रैक्टिकली": "practically",
    "सिस्टम": "system", "प्रोसेस": "process",
    "फॉर्म": "form", "फॉर्मेट": "format",
}

# Build a trie-based multi-word phrase set for longer Devanagari English phrases
DEVANAGARI_ENGLISH_PHRASES = {
    "वेब सीरीज": "web series",
    "सोशल मीडिया": "social media",
    "आर्टिफिशियल इंटेलिजेंस": "artificial intelligence",
    "मशीन लर्निंग": "machine learning",
    "डीप लर्निंग": "deep learning",
    "कस्टमर सर्विस": "customer service",
    "ह्यूमन रिसोर्स": "human resource",
}


# ── B3: Heuristic Devanagari English detector ──────────────────────────────
def is_likely_devanagari_english(word: str) -> bool:
    """
    Heuristic checks to identify Devanagari-transliterated English words
    that are NOT in our static dictionary.

    Signals that a Devanagari word is likely an English loanword:
    1. Ends in common English suffixes transliterated: -शन (tion/sion),
       -मेंट (ment), -इंग (ing), -ली (ly), -र (er/or), -ल (al/le)
    2. Contains ऑ (open-o vowel, not native to Hindi) — used for English 'o' as in 'office'
    3. Starts with common English-origin clusters in Hindi

    This is deliberately conservative — false negatives (missing English words)
    are preferred over false positives (tagging Hindi words as English).
    """
    if len(word) < 3:
        return False

    # Signal 1: Contains ऑ (open-o, almost exclusively in English loanwords)
    if "ऑ" in word:
        return True

    # Signal 2: Common English suffixes in Devanagari
    english_suffixes = [
        "शन",    # -tion/-sion: presentation → प्रेजेंटेशन
        "मेंट",  # -ment: management → मैनेजमेंट
        "इंग",   # -ing: training → ट्रेनिंग
        "नेस",   # -ness
        "टी",    # -ty: quality → क्वालिटी
        "इव",    # -ive: positive → पॉजिटिव
        "अल",    # -al: digital → डिजिटल
        "लर",    # -ler/-lar
    ]
    for suffix in english_suffixes:
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            return True

    return False


# ── B4: Main English tagger ───────────────────────────────────────────────

def tag_english_words(text: str) -> str:
    """
    Tag English words in a Hindi transcript with [EN]...[/EN] markers.

    Two-pass approach:
    Pass 1: Tag Roman-script English words directly.
    Pass 2: Tag Devanagari-transliterated English words using dictionary
            + heuristic detector.

    Returns the tagged string.
    """

    # Pass 1: Roman-script English
    # Replace sequences of ASCII letters with tagged versions
    def tag_roman(match):
        word = match.group(0)
        # Exclude pure number strings (shouldn't occur after normalization but safety)
        if word.isdigit():
            return word
        return f"[EN]{word}[/EN]"

    text = ROMAN_ENGLISH_PATTERN.sub(tag_roman, text)

    # Pass 2: Devanagari-transliterated English
    # Check multi-word phrases first (longer match wins)
    for phrase, english in sorted(DEVANAGARI_ENGLISH_PHRASES.items(),
                                   key=lambda x: -len(x[0])):
        if phrase in text:
            text = text.replace(phrase, f"[EN]{phrase}[/EN]")

    # Then single words
    words = text.split()
    tagged_words = []
    for word in words:
        # Skip already-tagged words
        if "[EN]" in word or "[/EN]" in word:
            tagged_words.append(word)
            continue

        # Strip trailing punctuation for lookup
        clean = re.sub(r"[।॥,\.!?;:\"]", "", word)

        if clean in DEVANAGARI_ENGLISH_WORDS:
            tagged_words.append(word.replace(clean, f"[EN]{clean}[/EN]"))
        elif is_likely_devanagari_english(clean):
            tagged_words.append(word.replace(clean, f"[EN]{clean}[/EN]"))
        else:
            tagged_words.append(word)

    return " ".join(tagged_words)


# ── B5: Test examples ─────────────────────────────────────────────────────

def run_english_detection_examples():
    print("\n" + "="*70)
    print("PART B: ENGLISH WORD DETECTION - Examples")
    print("="*70)

    test_cases = [
        # From the task description
        "मेरा इंटरव्यू बहुत अच्छा गया और मुझे जॉब मिल गई",
        "मेरा interview अच्छा गया",
        "ये problem solve नहीं हो रहा",

        # Real-world Hindi conversation examples
        "आजकल सोशल मीडिया पर बहुत content आता है",
        "उसने कहा कि deadline कल है",
        "मुझे अपना resume अपडेट करना है",
        "कंपनी ने नया project शुरू किया",
        "online classes में बहुत problem होती है",
        "आर्टिफिशियल इंटेलिजेंस का ज़माना आ गया",
        "हमारे ऑफिस में मीटिंग होगी",

        # Tricky: pure Hindi (should have no EN tags)
        "वहाँ काफी जंगली एरिया है",   # एरिया is English but Devanagari
        "अब काफी अच्छा होता है",       # Pure Hindi — no tags

        # Mixed script
        "मेरा mobile number है",
        "उसने Google पर search किया",
    ]

    for text in test_cases:
        tagged = tag_english_words(text)
        print(f"\n  Input : {text}")
        print(f"  Output: {tagged}")


# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE: Apply both operations together
# ─────────────────────────────────────────────────────────────────────────────

def cleanup_asr_output(raw_asr_text: str) -> Dict:
    """
    Full cleanup pipeline:
      1. Number normalization
      2. English word tagging

    Returns dict with intermediate and final results for analysis.
    """
    after_numbers = normalize_numbers(raw_asr_text)
    after_tagging = tag_english_words(after_numbers)

    return {
        "raw": raw_asr_text,
        "after_number_norm": after_numbers,
        "final": after_tagging,
    }


# ─────────────────────────────────────────────────────────────────────────────
# LOAD REAL DATA FROM GCS AND RUN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

# Dataset manifest (same as Q1)
DATASET_MANIFEST = [
    (245746, 825780), (291038, 825727), (246004, 988596), (93626, 990175),
    (286851, 526266), (494, 520199), (212729, 542785), (218779, 494019),
    (197862, 523045), (309629, 522951), (98604, 254219), (198074, 253253),
]

BASE_GCS = "https://storage.googleapis.com/upload_goai"

BASE_DIR = Path(__file__).resolve().parent.parent
TRANSCRIPT_INDEX_CACHE = BASE_DIR / "hindi_asr_data" / "transcription_index.json"

def _load_transcript_index_cache() -> Optional[Dict[str, List[str]]]:
    if not TRANSCRIPT_INDEX_CACHE.exists():
        return None
    try:
        with open(TRANSCRIPT_INDEX_CACHE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def _build_transcript_index_for_recordings(target_recording_ids: Set[int]) -> Dict[str, List[str]]:
    """
    Build an index recording_id(str) -> [user_id(str), ...] using public GCS listing.
    Only indexes the target recording IDs to keep it fast.
    """
    if not target_recording_ids:
        return {}

    endpoint = "https://storage.googleapis.com/storage/v1/b/upload_goai/o"
    index: Dict[str, List[str]] = {}
    found: Set[int] = set()
    page_token = None

    while True:
        params = {"maxResults": 1000}
        if page_token:
            params["pageToken"] = page_token

        try:
            r = requests.get(endpoint, params=params, timeout=30)
            r.raise_for_status()
            payload = r.json()
        except Exception as e:
            print(f"  [WARN] Could not build transcript index from GCS: {e}")
            break

        for item in payload.get("items", []) or []:
            name = item.get("name", "")
            m = re.match(r"^(\d+)/(\d+)_transcription\.json$", name)
            if not m:
                continue
            user_id_str, recording_id_str = m.group(1), m.group(2)
            try:
                rid_int = int(recording_id_str)
            except ValueError:
                continue
            if rid_int not in target_recording_ids:
                continue

            index.setdefault(recording_id_str, [])
            if user_id_str not in index[recording_id_str]:
                index[recording_id_str].append(user_id_str)
            found.add(rid_int)

        if found == target_recording_ids:
            break

        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    return index

def load_transcription_texts(manifest, max_entries=10):
    """Load raw transcription texts from GCS for pipeline demonstration."""
    texts = []

    # Resolve recording_id -> correct user_id(s) once, so we can recover from manifest mismatches.
    entry_pairs = manifest[:max_entries]
    target_recording_ids = {int(recording_id) for _, recording_id in entry_pairs}
    index_cache = _load_transcript_index_cache()
    if index_cache is None:
        index_cache = _build_transcript_index_for_recordings(target_recording_ids)

    for user_id, recording_id in entry_pairs:
        user_id_str = str(user_id)
        recording_id_str = str(recording_id)

        candidate_user_ids = [user_id_str] + [
            u for u in (index_cache.get(recording_id_str, []) if index_cache else []) if u != user_id_str
        ]

        loaded = False
        for candidate_uid in candidate_user_ids:
            url = f"{BASE_GCS}/{candidate_uid}/{recording_id}_transcription.json"
            try:
                r = requests.get(url, timeout=15)
                if r.status_code != 200:
                    continue
                segments = r.json()
                for seg in segments:
                    text = seg.get("text", "").strip()
                    if text and len(text) > 10:
                        texts.append({
                            # Store the candidate UID that actually worked.
                            "user_id": int(candidate_uid) if candidate_uid.isdigit() else user_id,
                            "recording_id": recording_id,
                            "text": text
                        })
                loaded = True
                break
            except Exception:
                continue

        if not loaded:
            print(f"  [WARN] Could not load transcription for recording_id={recording_id}")
    return texts


def run_pipeline_on_real_data():
    print("\n" + "="*70)
    print("RUNNING PIPELINE ON REAL TRANSCRIPTION DATA")
    print("="*70)

    print("[*] Loading transcription texts from GCS...")
    texts = load_transcription_texts(DATASET_MANIFEST, max_entries=8)
    print(f"[*] Loaded {len(texts)} segments")

    results = []
    for item in texts:
        result = cleanup_asr_output(item["text"])
        result["user_id"] = item["user_id"]
        result["recording_id"] = item["recording_id"]
        results.append(result)

    # Save to CSV (must not crash when results is empty)
    cols = ["user_id", "recording_id", "raw", "after_number_norm", "final"]
    if not results:
        df = pd.DataFrame(columns=cols)
    else:
        df = pd.DataFrame(results)
        # If some rows are missing keys, keep columns consistent.
        df = df.reindex(columns=cols)
    df.to_csv("q2_pipeline_output.csv", index=False, encoding="utf-8-sig")
    print(f"[*] Saved pipeline output to q2_pipeline_output.csv")

    # Print sample
    print("\n-- Sample pipeline outputs ---------------------------------------------")
    for r in results[:5]:
        if r["raw"] != r["final"]:   # Only show rows where something changed
            print(f"\n  RAW   : {r['raw']}")
            if r["after_number_norm"] != r["raw"]:
                print(f"  NUM   : {r['after_number_norm']}")
            if r["final"] != r["after_number_norm"]:
                print(f"  FINAL : {r['final']}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_number_normalization_examples()
    run_english_detection_examples()
    run_pipeline_on_real_data()

    print("\nDONE. Output file: q2_pipeline_output.csv")


