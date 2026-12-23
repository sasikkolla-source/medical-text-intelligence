# Medical Text Intelligence

A simple, rule-based clinical NLP starter project.

## Features
- Entity extraction: symptoms, conditions, medications, tests, anatomy, dosages, vitals
- Negation detection ("denies fever" -> negated)
- Section splitting (HPI, Assessment, Plan ...)
- Red-flag alerts (ignored when negated)
- Extractive summary

## Run
    # CLI (no installs needed)
    python medtext.py                 # runs on a built-in sample note
    python medtext.py note.txt --json

    # Web UI
    pip install -r requirements.txt
    streamlit run app.py

## Extend
- Grow the `LEXICON` in `medtext.py`, or load SNOMED / RxNorm / UMLS terms
- Swap rules for scispaCy / a Hugging Face biomedical NER model (e.g. `d4data/biomedical-ner-all`)
- Add ICD-10 coding, PHI de-identification, or an LLM summarizer

> Educational prototype. Not a medical device; do not use for diagnosis or treatment.
