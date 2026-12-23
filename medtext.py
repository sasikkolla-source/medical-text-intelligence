"""
Medical Text Intelligence - core engine (no heavy dependencies).

Features
  1. Entity extraction  : symptoms, conditions, medications, tests, anatomy,
                          dosages, vitals
  2. Negation detection : "denies chest pain" -> chest pain is NEGATED
  3. Section splitting  : HPI, Assessment, Plan, ...
  4. Red-flag alerts    : potentially urgent findings (only if not negated)
  5. Extractive summary : most informative sentences

NOT a medical device. For learning / prototyping only.
Usage:  python medtext.py note.txt [--json]
"""
import re
import sys
import json
from collections import Counter
from dataclasses import dataclass, asdict, field

# --------------------------------------------------------------------------
# 1. Lexicons (extend these, or replace with a UMLS / SNOMED / spaCy model)
# --------------------------------------------------------------------------
LEXICON = {
    "SYMPTOM": [
        "chest pain", "shortness of breath", "dyspnea", "cough", "fever", "chills",
        "headache", "dizziness", "nausea", "vomiting", "diarrhea", "fatigue",
        "abdominal pain", "back pain", "joint pain", "rash", "palpitations",
        "sore throat", "weight loss", "swelling", "blurred vision", "numbness",
        "weakness", "confusion", "wheezing", "loss of appetite", "night sweats",
    ],
    "CONDITION": [
        "hypertension", "diabetes", "type 2 diabetes", "type 1 diabetes", "asthma",
        "copd", "pneumonia", "stroke", "myocardial infarction", "heart failure",
        "atrial fibrillation", "anemia", "depression", "anxiety", "hyperlipidemia",
        "chronic kidney disease", "migraine", "tuberculosis", "sepsis", "covid-19",
        "influenza", "gastritis", "hypothyroidism", "osteoarthritis", "cancer",
    ],
    "MEDICATION": [
        "metformin", "insulin", "lisinopril", "amlodipine", "atorvastatin",
        "aspirin", "ibuprofen", "paracetamol", "acetaminophen", "amoxicillin",
        "azithromycin", "omeprazole", "pantoprazole", "salbutamol", "albuterol",
        "prednisone", "warfarin", "clopidogrel", "metoprolol", "losartan",
        "levothyroxine", "furosemide", "gabapentin", "sertraline", "cetirizine",
    ],
    "TEST": [
        "ecg", "ekg", "x-ray", "chest x-ray", "ct scan", "mri", "ultrasound",
        "blood test", "cbc", "hba1c", "troponin", "lipid panel", "urinalysis",
        "echocardiogram", "biopsy", "culture", "spirometry", "pcr",
    ],
    "ANATOMY": [
        "heart", "lung", "lungs", "liver", "kidney", "brain", "chest", "abdomen",
        "throat", "knee", "spine", "stomach", "thyroid", "colon",
    ],
}

RED_FLAGS = {
    "chest pain": "Possible cardiac event",
    "shortness of breath": "Respiratory distress",
    "stroke": "Neurological emergency",
    "myocardial infarction": "Cardiac emergency",
    "sepsis": "Life-threatening infection",
    "confusion": "Altered mental status",
    "numbness": "Possible neurological event",
    "blurred vision": "Possible neurological / ocular event",
    "weight loss": "Unexplained weight loss - evaluate further",
}

NEGATION_TRIGGERS = [
    "no", "denies", "denied", "without", "negative for", "absence of", "free of",
    "no evidence of", "no history of", "not", "never", "ruled out", "no signs of",
    "no complaints of",
]
POST_NEGATION = ["ruled out", "was negative", "is negative", "not present", "absent"]
SCOPE_BREAKERS = ["but", "however", "although", "except", "though", "which"]

SECTION_HEADERS = [
    "chief complaint", "history of present illness", "hpi", "past medical history",
    "pmh", "medications", "allergies", "family history", "social history",
    "review of systems", "physical exam", "examination", "vitals", "assessment",
    "impression", "diagnosis", "plan", "recommendations", "follow up", "labs",
]

DOSAGE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|g|ml|iu|units?)\b"
    r"(?:\s+(?:once|twice|three times)?\s*(?:daily|a day|weekly|bid|tid|qid|prn|qhs|q\d+h))?",
    re.I,
)
VITALS_RE = {
    "BLOOD_PRESSURE": re.compile(r"\b(?:bp|blood pressure)\s*[:=]?\s*\d{2,3}/\d{2,3}", re.I),
    "HEART_RATE": re.compile(r"\b(?:hr|heart rate|pulse)\s*[:=]?\s*\d{2,3}", re.I),
    "TEMPERATURE": re.compile(r"\b(?:temp|temperature)\s*[:=]?\s*\d{2,3}(?:\.\d)?\s?(?:°?\s?[cf])?", re.I),
    "SPO2": re.compile(r"\b(?:spo2|o2 sat(?:uration)?)\s*[:=]?\s*\d{2,3}\s?%?", re.I),
}
STOPWORDS = set(
    "a an the and or of to in on for with at by from is was are were be been it this "
    "that as has have had patient pt he she they his her their".split()
)


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------
@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int
    negated: bool = False


@dataclass
class Analysis:
    entities: list = field(default_factory=list)
    sections: dict = field(default_factory=dict)
    red_flags: list = field(default_factory=list)
    summary: str = ""
    stats: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        return d


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _build_patterns():
    pats = []
    for label, terms in LEXICON.items():
        for t in terms:
            pats.append((label, t, re.compile(r"(?<![\w-])" + re.escape(t) + r"(?![\w-])", re.I)))
    pats.sort(key=lambda p: -len(p[1]))  # longest first
    return pats


_PATTERNS = _build_patterns()


def split_sentences(text):
    """Yield (start, end, sentence) spans; keeps global offsets."""
    for m in re.finditer(r"[^\n]+?(?:[.!?](?=\s|$)|$)", text, re.M):
        s = m.group().strip()
        if s:
            yield m.start(), m.end(), s


def split_sections(text):
    names = "|".join(re.escape(h) for h in sorted(SECTION_HEADERS, key=len, reverse=True))
    rx = re.compile(rf"^\s*({names})\s*:\s*", re.I | re.M)
    matches = list(rx.finditer(text))
    if not matches:
        return {"full text": text.strip()}
    sections = {}
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        sections["preamble"] = text[: matches[0].start()].strip()
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[m.group(1).lower()] = text[m.end():end].strip()
    return sections


def is_negated(sentence, ent_start, ent_end):
    """Simple NegEx-style check inside one sentence (offsets relative to sentence)."""
    before = sentence[:ent_start].lower()
    # cut scope at breakers like "but" / "however"
    for b in SCOPE_BREAKERS:
        idx = before.rfind(f" {b} ")
        if idx != -1:
            before = before[idx + len(b) + 2:]
    window = " ".join(re.findall(r"[\w-]+", before)[-6:])
    for trig in NEGATION_TRIGGERS:
        if re.search(rf"(?:^|\s){re.escape(trig)}(?:\s|$)", window):
            return True
    after = " ".join(re.findall(r"[\w-]+", sentence[ent_end:].lower())[:4])
    return any(p in after for p in POST_NEGATION)


# --------------------------------------------------------------------------
# Core pipeline
# --------------------------------------------------------------------------
def extract_entities(text):
    spans = []  # (start, end, text, label)

    for label, rx in VITALS_RE.items():
        for m in rx.finditer(text):
            spans.append((m.start(), m.end(), m.group().strip(), label))
    for m in DOSAGE_RE.finditer(text):
        spans.append((m.start(), m.end(), m.group().strip(), "DOSAGE"))
    for label, _term, rx in _PATTERNS:
        for m in rx.finditer(text):
            spans.append((m.start(), m.end(), m.group(), label))

    # resolve overlaps: earliest first, then longest
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    chosen, last_end = [], -1
    for s in spans:
        if s[0] >= last_end:
            chosen.append(s)
            last_end = s[1]

    entities = []
    sentences = list(split_sentences(text))
    for start, end, t, label in chosen:
        ent = Entity(t, label, start, end)
        if label in ("SYMPTOM", "CONDITION"):
            for s_start, s_end, sent in sentences:
                if s_start <= start < s_end:
                    off = text.find(sent, s_start)
                    ent.negated = is_negated(sent, start - off, end - off)
                    break
        entities.append(ent)
    return entities


def detect_red_flags(entities):
    seen, flags = set(), []
    for e in entities:
        key = e.text.lower()
        if key in RED_FLAGS and not e.negated and key not in seen:
            seen.add(key)
            flags.append({"finding": e.text, "reason": RED_FLAGS[key]})
    return flags


def summarize(text, entities, max_sentences=3):
    sentences = [s for _, _, s in split_sentences(text) if len(s.split()) > 3]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    words = [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOPWORDS]
    freq = Counter(words)
    ent_words = {e.text.lower() for e in entities if not e.negated}
    scored = []
    for i, s in enumerate(sentences):
        toks = [w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOPWORDS]
        if not toks:
            continue
        score = sum(freq[w] for w in toks) / len(toks)
        score += 2 * sum(1 for e in ent_words if e in s.lower())
        scored.append((score, i, s))
    top = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return " ".join(s for _, _, s in top)


def analyze(text):
    entities = extract_entities(text)
    counts = Counter(e.label for e in entities)
    return Analysis(
        entities=[asdict(e) for e in entities],
        sections=split_sections(text),
        red_flags=detect_red_flags(entities),
        summary=summarize(text, entities),
        stats={
            "words": len(text.split()),
            "entities": len(entities),
            "negated": sum(e.negated for e in entities),
            "by_label": dict(counts),
        },
    )


SAMPLE_NOTE = """Chief Complaint: Chest pain and shortness of breath for 2 days.

History of Present Illness: 58-year-old male with hypertension and type 2 diabetes presents with chest pain radiating to the left arm. He denies fever, cough, or vomiting. No evidence of stroke. Symptoms worsen on exertion.

Medications: Metformin 500 mg twice daily, lisinopril 10 mg daily, aspirin 75 mg daily.

Vitals: BP 160/95, HR 102, Temp 98.6 F, SpO2 94%

Assessment: Suspected acute coronary syndrome. ECG and troponin ordered. Pneumonia ruled out on chest x-ray.

Plan: Admit for observation, start clopidogrel 75 mg daily, cardiology consult.
"""

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    raw = open(args[0], encoding="utf-8").read() if args else SAMPLE_NOTE
    result = analyze(raw)
    if "--json" in sys.argv:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print("=== ENTITIES ===")
        for e in result.entities:
            neg = "  [NEGATED]" if e["negated"] else ""
            print(f"{e['label']:<16} {e['text']}{neg}")
        print("\n=== RED FLAGS ===")
        for f in result.red_flags or [{"finding": "none", "reason": ""}]:
            print(f"! {f['finding']}: {f['reason']}")
        print("\n=== SUMMARY ===\n" + result.summary)
        print("\n=== STATS ===", result.stats)
