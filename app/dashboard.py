"""Review queue for held and flagged challans.

    pip install streamlit pandas
    python scripts/simulate.py          # creates data/decisions.jsonl
    streamlit run app/dashboard.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "data" / "decisions.jsonl"
LABEL = {"hold": "Held", "review": "Needs review", "issue": "Issued"}

st.set_page_config(page_title="platewatch review", layout="wide")
st.title("Challan review queue")
st.caption("Simulated events from scripts/simulate.py, not real challans.")

if not DATA.exists():
    st.info("No decisions yet. Run `python scripts/simulate.py` first.")
    st.stop()

rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
df = pd.DataFrame(rows)
df["reason"] = df["reasons"].apply(lambda rs: rs[0]["code"] if rs else "")

c1, c2, c3 = st.columns(3)
c1.metric("Held", int((df.outcome == "hold").sum()))
c2.metric("Needs review", int((df.outcome == "review").sum()))
c3.metric("Issued (sample)", int((df.outcome == "issue").sum()))

left, right = st.columns([1, 2])
with left:
    show = st.multiselect("Show", list(LABEL), default=["hold", "review"], format_func=LABEL.get)
    reason = st.selectbox("Reason", ["All"] + sorted(df.reason.unique()))
view = df[df.outcome.isin(show)]
if reason != "All":
    view = view[view.reason == reason]

with right:
    st.caption(f"{len(view)} case(s)")
    for _, r in view.head(50).iterrows():
        with st.expander(f"{r.plate or 'unreadable'}  ·  {LABEL[r.outcome]}  ·  {r.reason}"):
            st.write(f"**Camera** {r.camera}  ·  **Time** {r.time}  ·  **Vehicle seen** {r.seen}")
            for item in r.reasons:
                st.write(f"- {item['detail']}")
            if r.candidate_plates:
                st.write("**Plate this vehicle more likely carries:** " + ", ".join(r.candidate_plates))
