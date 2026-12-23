"""Streamlit UI for Medical Text Intelligence.  Run:  streamlit run app.py"""
import html
import pandas as pd
import streamlit as st
from medtext import analyze, SAMPLE_NOTE

COLORS = {
    "SYMPTOM": "#ffd6d6", "CONDITION": "#ffe8b3", "MEDICATION": "#cfe8ff",
    "TEST": "#d9f2d9", "ANATOMY": "#e6dcf7", "DOSAGE": "#cdeff0",
    "BLOOD_PRESSURE": "#f3e1ec", "HEART_RATE": "#f3e1ec",
    "TEMPERATURE": "#f3e1ec", "SPO2": "#f3e1ec",
}

st.set_page_config(page_title="Medical Text Intelligence", page_icon="🩺", layout="wide")
st.title("🩺 Medical Text Intelligence")
st.caption("Extract entities, detect negation, flag red alerts and summarize clinical notes. "
           "Prototype only - not for clinical use.")

text = st.text_area("Paste a clinical note", value=SAMPLE_NOTE, height=260)

if st.button("Analyze", type="primary") and text.strip():
    res = analyze(text)

    c1, c2, c3 = st.columns(3)
    c1.metric("Words", res.stats["words"])
    c2.metric("Entities", res.stats["entities"])
    c3.metric("Negated findings", res.stats["negated"])

    for f in res.red_flags:
        st.error(f"🚩 **{f['finding']}** - {f['reason']}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Highlighted", "Entities", "Summary", "Sections", "JSON"])

    with tab1:
        out, pos = [], 0
        for e in res.entities:
            out.append(html.escape(text[pos:e["start"]]))
            style = f"background:{COLORS.get(e['label'], '#eee')};padding:1px 4px;border-radius:4px;"
            if e["negated"]:
                style += "text-decoration:line-through;"
            out.append(f"<span style='{style}' title='{e['label']}'>{html.escape(e['text'])}</span>")
            pos = e["end"]
        out.append(html.escape(text[pos:]))
        st.markdown("<div style='white-space:pre-wrap;line-height:1.8'>" + "".join(out) + "</div>",
                    unsafe_allow_html=True)
        st.caption("Struck-through = negated (e.g. 'denies fever').")

    with tab2:
        df = pd.DataFrame(res.entities)[["text", "label", "negated"]] if res.entities else pd.DataFrame()
        st.dataframe(df, use_container_width=True)

    with tab3:
        st.write(res.summary)

    with tab4:
        for name, body in res.sections.items():
            st.subheader(name.title())
            st.write(body)

    with tab5:
        st.json(res.to_dict())
