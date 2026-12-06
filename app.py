"""
StreetSense - complaint routing demo.

One screen. A free-text civic complaint goes in; a routing decision comes out: either the
complaint is confident enough to be sent to a department automatically, or it goes to a human
with the model's top three guesses.

The app ships the trained model and its scores, not the complaint data. The complaints are real
people's reports, so the history stays out of the repository and out of this interface.

Run locally:  streamlit run app.py
"""
import base64
import json
import os
import re

import joblib
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model.joblib")
META = os.path.join(HERE, "metadata.json")

st.set_page_config(
    page_title="StreetSense - complaint routing",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="auto",
)

# --------------------------------------------------------------------------- palette and type
# One accent (the deep green from the logo mark) for the product and for an automatic decision,
# one amber for a decision that needs a person, greys for everything else.
CSS = """
<style>
:root {
  --ink: #14171a;
  --muted: #667085;
  --line: #e4e7ec;
  --line-soft: #eef0f2;
  --paper: #ffffff;
  --wash: #f7f8f7;
  --green: #14532d;
  --green-soft: #ecf4ef;
  --amber: #a2610a;
  --amber-mark: #f4b942;
  --amber-soft: #fdf4e4;
  --t-display: 1.85rem;
  --t-h: 1.1rem;
  --t-body: 0.95rem;
  --t-sm: 0.82rem;
  --t-micro: 0.71rem;
}

/* Streamlit chrome out of the way, sidebar toggle kept. */
[data-testid="stToolbar"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], #MainMenu, footer {display: none !important;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebarCollapsedControl"] {color: var(--ink);}

html, body, .stApp, [class*="css"], button, input, textarea, select {
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue",
               Arial, sans-serif;
  color: var(--ink);
}
.stApp {background: var(--paper);}
.block-container {max-width: 1060px; padding-top: 0.8rem; padding-bottom: 3rem;}
p, li, .stMarkdown {font-size: var(--t-body); line-height: 1.62;}

/* ---------------------------------------------------------------- header */
.ss-head {display: flex; align-items: center; gap: 14px; padding: 6px 0 20px 0;
  border-bottom: 1px solid var(--line); margin-bottom: 26px;}
.ss-mark {width: 40px; height: 40px; border-radius: 10px; flex: 0 0 40px;
  object-fit: contain; display: block;}
.ss-name {font-size: var(--t-display); font-weight: 680; letter-spacing: -0.021em; line-height: 1.05;}
.ss-sub {font-size: var(--t-sm); color: var(--muted); margin-top: 5px; line-height: 1.45;}

.ss-label {font-size: var(--t-micro); letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--muted); font-weight: 600; margin-bottom: 8px;}

/* ---------------------------------------------------------------- input */
div[data-testid="stTextArea"] textarea {
  border: 1px solid var(--line); border-radius: 12px; padding: 14px 15px;
  font-size: var(--t-body); line-height: 1.55; background: var(--paper); color: var(--ink);
  box-shadow: none;
}
div[data-testid="stTextArea"] textarea:focus {border-color: var(--green); box-shadow: 0 0 0 3px var(--green-soft);}
div[data-testid="stTextArea"] label {display: none;}

div[data-testid="stButton"] > button {
  border-radius: 999px; border: 1px solid var(--line); background: var(--paper);
  color: var(--ink); font-size: var(--t-sm); font-weight: 500; padding: 7px 15px;
  min-height: 0; box-shadow: none; transition: border-color .15s, background .15s;
}
div[data-testid="stButton"] > button:hover {border-color: #cfd4da; background: var(--wash); color: var(--ink);}
div[data-testid="stButton"] > button:focus:not(:active) {border-color: var(--green); color: var(--green);}
div[data-testid="stButton"] > button[kind="primary"],
div[data-testid="stBaseButton-primary"] {
  background: var(--green); border-color: var(--green); color: #fff; font-weight: 560;
  padding: 10px 22px; font-size: var(--t-body);
}
div[data-testid="stButton"] > button[kind="primary"]:hover,
div[data-testid="stBaseButton-primary"]:hover {background: #0f3f22; color: #fff;}

.ss-chips {display: flex; gap: 8px; flex-wrap: wrap; margin: 2px 0 18px 0;}

/* ---------------------------------------------------------------- result card */
.ss-card {border: 1px solid var(--line); border-radius: 18px; padding: 26px 28px 24px 28px;
  margin: 22px 0 8px 0; background: var(--paper); max-width: 780px;}
.ss-pill {display: inline-flex; align-items: center; gap: 7px; font-size: var(--t-micro);
  font-weight: 650; letter-spacing: 0.07em; text-transform: uppercase;
  padding: 5px 11px 5px 9px; border-radius: 999px;}
.ss-pill i {width: 7px; height: 7px; border-radius: 50%; display: inline-block;}
.ss-pill.auto {background: var(--green-soft); color: var(--green);}
.ss-pill.auto i {background: var(--green);}
.ss-pill.human {background: var(--amber-soft); color: var(--amber);}
.ss-pill.human i {background: var(--amber);}

.ss-cat {font-size: 1.62rem; font-weight: 660; letter-spacing: -0.018em; line-height: 1.18;
  margin: 14px 0 2px 0;}
.ss-conf {display: flex; align-items: baseline; gap: 8px; margin-bottom: 16px;}
.ss-conf b {font-size: 1.28rem; font-weight: 640; font-variant-numeric: tabular-nums;}
.ss-conf span {font-size: var(--t-sm); color: var(--muted);}

.ss-track {position: relative; height: 12px; border-radius: 999px; background: var(--line-soft);}
.ss-fill {height: 12px; border-radius: 999px;}
.ss-gap {position: absolute; top: 0; height: 12px; border-radius: 0 999px 999px 0;
  background: repeating-linear-gradient(45deg, var(--amber-soft), var(--amber-soft) 4px,
  #f8e6c6 4px, #f8e6c6 8px);}
.ss-gmark {position: absolute; top: -6px; height: 24px; width: 2px; background: var(--ink);
  border-radius: 2px; box-shadow: 0 0 0 2px #fff;}
.ss-gmark:after {content: ""; position: absolute; left: -4px; bottom: -3px; width: 10px; height: 10px;
  background: var(--ink); border-radius: 50%;}
.ss-scale {display: flex; justify-content: space-between; margin-top: 9px;
  font-size: var(--t-micro); color: var(--muted); font-variant-numeric: tabular-nums;}
.ss-scale b {color: var(--ink); font-weight: 600;}

.ss-hr {height: 1px; background: var(--line); margin: 22px 0 18px 0;}
.ss-t3row {display: grid; grid-template-columns: 1fr 64px; gap: 2px 12px; align-items: baseline;
  padding: 7px 0;}
.ss-t3name {font-size: var(--t-sm); color: var(--ink); overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap;}
.ss-t3val {font-size: var(--t-sm); color: var(--muted); text-align: right;
  font-variant-numeric: tabular-nums;}
.ss-t3bar {grid-column: 1 / -1; height: 5px; background: var(--line-soft); border-radius: 999px;
  overflow: hidden;}
.ss-t3bar i {display: block; height: 5px; border-radius: 999px;}
.ss-next {background: var(--wash); border-radius: 12px; padding: 14px 16px; margin-top: 18px;
  font-size: var(--t-sm); line-height: 1.6; color: var(--ink);}
.ss-foot {font-size: var(--t-micro); color: var(--muted); margin-top: 12px; line-height: 1.5;}

/* ---------------------------------------------------------------- sidebar */
[data-testid="stSidebar"] {background: var(--wash); border-right: 1px solid var(--line);}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {padding-top: 0.4rem;}
.ss-side-h {font-size: var(--t-micro); letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--muted); font-weight: 650; margin: 4px 0 12px 0;}
.ss-facts {margin: 0 0 6px 0;}
.ss-facts div {display: flex; justify-content: space-between; gap: 12px; padding: 7px 0;
  border-bottom: 1px solid var(--line-soft); font-size: var(--t-sm);}
.ss-facts dt {color: var(--muted); margin: 0;}
.ss-facts dd {margin: 0; font-weight: 600; font-variant-numeric: tabular-nums; text-align: right;}
.ss-side-note {font-size: var(--t-micro); color: var(--muted); line-height: 1.6; margin-top: 14px;}
.ss-side-note b {color: var(--ink); font-weight: 600;}

/* ---------------------------------------------------------------- tabs and chart */
.stTabs [role="tablist"] {gap: 26px; border-bottom: 1px solid var(--line);}
.stTabs [role="tab"] {padding: 10px 0; font-size: var(--t-sm); font-weight: 550; color: var(--muted);
  background: transparent;}
.stTabs [role="tab"][aria-selected="true"] {color: var(--ink);}
.stTabs .react-aria-SelectionIndicator {background-color: var(--green) !important;}
.ss-chart {max-width: 560px; margin: 6px auto 0 auto;}
.ss-chart svg {width: 100%; height: auto; display: block;}
.ss-legend {display: flex; gap: 22px; justify-content: center; flex-wrap: wrap; margin-top: 14px;
  font-size: var(--t-sm); color: var(--ink);}
.ss-legend .lg {display: inline-flex; align-items: center; gap: 8px;}
.ss-legend .dot {width: 11px; height: 11px; border-radius: 50%; display: inline-block; flex: 0 0 11px;}
.ss-legend .dot.chosen {background: var(--amber-mark); border: 2px solid var(--ink);}
.ss-legend .dot.hollow {background: #fff; border: 2px solid var(--green);}

.ss-table {width: 100%; border-collapse: collapse; font-size: var(--t-sm); margin-top: 4px;}
.ss-table th {text-align: left; font-size: var(--t-micro); letter-spacing: 0.07em;
  text-transform: uppercase; color: var(--muted); font-weight: 600; padding: 0 10px 8px 0;
  border-bottom: 1px solid var(--line);}
.ss-table td {padding: 8px 10px 8px 0; border-bottom: 1px solid var(--line-soft);
  font-variant-numeric: tabular-nums;}
.ss-table td:first-child {font-variant-numeric: normal;}
.ss-table tr.best td {font-weight: 640;}
.ss-table td.num, .ss-table th.num {text-align: right;}
.ss-bar-row {display: grid; grid-template-columns: 1fr 46px; gap: 2px 10px; padding: 5px 0;
  font-size: var(--t-sm);}
.ss-bar-row span:last-child {text-align: right; color: var(--muted); font-variant-numeric: tabular-nums;}
.ss-bar-row i {grid-column: 1 / -1; display: block; height: 5px; border-radius: 999px;
  background: var(--green-soft); overflow: hidden;}
.ss-bar-row i b {display: block; height: 5px; border-radius: 999px; background: var(--green);}

/* ---------------------------------------------------------------- narrow screens */
@media (max-width: 700px) {
  :root {--t-display: 1.45rem; --t-body: 0.94rem;}
  .block-container {padding-left: 1.05rem; padding-right: 1.05rem; padding-top: 0.4rem;}
  .ss-head {gap: 11px; padding-bottom: 16px; margin-bottom: 20px;}
  .ss-mark {width: 34px; height: 34px; flex: 0 0 34px;}
  .ss-card {padding: 20px 17px 18px 17px; border-radius: 15px;}
  .ss-cat {font-size: 1.3rem;}
  .ss-conf b {font-size: 1.12rem;}
  .ss-t3row {grid-template-columns: 1fr 54px;}
  .ss-table {font-size: 0.78rem;}
  .ss-table td, .ss-table th {padding-right: 6px;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def normalise_text(s):
    """The same cleaning the notebook applies before vectorising. It must match, or the model
    sees different input at run time than it saw in training."""
    s = str(s).lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@st.cache_resource(show_spinner="Loading the model...")
def load():
    with open(META) as f:
        meta = json.load(f)
    return joblib.load(MODEL), meta


# The model is not shipped inside the code: the notebook writes it. If it is missing, say so in
# plain words instead of letting the page die on a traceback nobody can read.
MISSING = [os.path.relpath(p, HERE) for p in (MODEL, META) if not os.path.exists(p)]
if MISSING:
    st.markdown(
        "<div class='ss-head'><div><div class='ss-name'>StreetSense</div></div></div>",
        unsafe_allow_html=True,
    )
    st.error(
        "**The model files are not here yet.**\n\n"
        "This page needs the model files that the notebook creates, and these are missing: "
        + ", ".join(f"`{m}`" for m in MISSING)
        + ".\n\n"
        "To fix it:\n\n"
        "1. Open `StreetSense_Model.ipynb` in Google Colab.\n"
        "2. Choose **Runtime > Run all** and wait for the last cell. It writes an `artifacts` "
        "folder.\n"
        "3. In the Colab file panel, open the `artifacts` folder and download the files "
        "inside it: `model.joblib`, `metadata.json` and `model_scores.csv`.\n"
        "4. Put those files in the same folder as `app.py`, with the same names.\n"
        "5. Reload this page.\n\n"
        "Nothing else is wrong: the app is fine, it just has no trained model to load."
    )
    st.stop()

model, meta = load()
threshold = float(meta["threshold"])

# --------------------------------------------------------------------------- header
def _logo():
    # Either file works; the vector first, the PNG as the fallback. Missing both is not fatal.
    for name, mime in (("logo.svg", "image/svg+xml"), ("logo.png", "image/png")):
        try:
            with open(os.path.join(HERE, name), "rb") as f:
                return ("<img class='ss-mark' alt='StreetSense' src='data:%s;base64,%s'>"
                        % (mime, base64.b64encode(f.read()).decode()))
        except OSError:
            continue
    return ""


LOGO = _logo()
st.markdown(
    f"""<div class="ss-head">{LOGO}
<div>
  <div class="ss-name">StreetSense</div>
  <div class="ss-sub">Reads a civic complaint and decides whether it can be routed to a desk
  automatically, or whether a person should see it first.</div>
</div></div>""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- input, first on the page
if "complaint" not in st.session_state:
    st.session_state.complaint = st.query_params.get("q", "") or ""

examples = {
    "Garbage": "Garbage has not been collected from our street for ten days. The dump is "
               "spreading and there is a bad smell near the school gate.",
    "Pothole": "There is a large pothole in the middle of the road near the bus stop. Two "
               "wheelers are falling into it every morning.",
    "Street light": "The street light outside house number 12 has not worked for three weeks. "
                    "The whole lane is dark after 7 pm.",
    "Ambiguous": "Something is wrong near the park and nobody is doing anything about it.",
}

st.markdown("<div class='ss-label'>The complaint</div>", unsafe_allow_html=True)
complaint = st.text_area(
    "The complaint",
    key="complaint",
    height=112,
    placeholder="Paste or type the complaint, or pick one of the examples below.",
    label_visibility="collapsed",
)

st.markdown("<div class='ss-label'>Examples, written by us, not taken from the dataset</div>",
            unsafe_allow_html=True)


def use_example(text):
    """Runs before the page is drawn, so the text area picks the value up on the same rerun."""
    st.session_state.complaint = text


cols = st.columns(len(examples))
picked = False
for col, (label, text) in zip(cols, examples.items()):
    if col.button(label, width="stretch", key=f"chip_{label}", on_click=use_example, args=(text,)):
        picked = True

route = st.button("Route this complaint", type="primary")
autorun = bool(st.query_params.get("q"))

# --------------------------------------------------------------------------- the decision
if route or picked or autorun:
    text = normalise_text(complaint)
    if len(text.split()) < 3:
        st.warning(
            "Add a few more words. A three-word complaint carries almost no signal, and this is "
            "exactly the case a real triage desk sends to a person."
        )
        st.stop()

    proba = model.predict_proba([text])[0]
    classes = model.classes_
    order = proba.argsort()[::-1]
    confidence = float(proba[order[0]])
    auto = confidence >= threshold
    top = [(classes[i], float(proba[i])) for i in order[:3]]

    colour = "#14532d" if auto else "#a2610a"
    pill = ("<div class='ss-pill auto'><i></i>Auto-routed</div>" if auto
            else "<div class='ss-pill human'><i></i>Needs a human</div>")
    gap = ""
    if not auto:
        gap = (f"<div class='ss-gap' style='left:{confidence * 100:.2f}%;"
               f"width:{max(threshold - confidence, 0) * 100:.2f}%'></div>")
    rows = "".join(
        f"<div class='ss-t3row'><span class='ss-t3name'>{name}</span>"
        f"<span class='ss-t3val'>{p * 100:.1f}%</span>"
        f"<span class='ss-t3bar'><i style='width:{max(p * 100, 1.5):.2f}%;background:{colour}'></i></span></div>"
        for name, p in top
    )
    if auto:
        nxt = ("The complaint goes to the department's queue without a human reading it first. "
               f"At this confidence the model is right about {meta['test_accuracy_on_routed']:.1%} "
               "of the time.")
    else:
        nxt = ("A person reads it and picks from the top three. On the complaints that reach a "
               "human, the right answer is in the top three 86.4% of the time, so the list is "
               "usually enough.")

    card = (
        "<div class='ss-card'>"
        + pill
        + "<div class='ss-label' style='margin-top:16px'>Predicted category</div>"
        + f"<div class='ss-cat'>{classes[order[0]]}</div>"
        + f"<div class='ss-conf'><b>{confidence * 100:.1f}%</b><span>confident</span></div>"
        + "<div class='ss-track'>"
        + f"<div class='ss-fill' style='width:{confidence * 100:.2f}%;background:{colour}'></div>"
        + gap
        + f"<div class='ss-gmark' style='left:{threshold * 100:.2f}%'></div>"
        + "</div>"
        + "<div class='ss-scale'><span>0%</span><span><b>"
        + f"{threshold * 100:.1f}%</b> is the bar to route without a person</span><span>100%</span></div>"
        + "<div class='ss-hr'></div>"
        + "<div class='ss-label'>Top three, with probabilities</div>"
        + rows
        + f"<div class='ss-next'>{nxt}</div>"
        + "<div class='ss-foot'>Confidence is the model's own probability, not a calibrated "
          "frequency. That distinction is in the limitations.</div>"
        + "</div>"
    )
    st.markdown(card, unsafe_allow_html=True)

    with st.expander("How this decision was made"):
        st.markdown(
            f"""
The complaint is lowercased and reduced to letters only. It is turned into word counts
(unigrams and bigrams, stop words removed) by the same `CountVectorizer` the notebook fits, then
scored by a logistic regression trained on {meta['rows']:,} labelled complaints. The model returns
one probability per category.

The decision uses the top probability only. Above {threshold:.3f} it is routed; below it, a human
decides. That threshold was not guessed: we fixed the target first (95% accuracy on the complaints
we route), found the largest share of complaints that holds that target **on the validation set**,
and then applied the threshold once to the test set.

On the test set that gives {meta['test_coverage_at_threshold']:.1%} of complaints routed
automatically at {meta['test_accuracy_on_routed']:.1%} accuracy, with the rest going to a human.
"""
        )

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        f"""<div class="ss-side-h">The model</div>
<dl class="ss-facts">
  <div><dt>Trained on</dt><dd>{meta['rows']:,} complaints</dd></div>
  <div><dt>Categories</dt><dd>{len(meta['classes'])}</dd></div>
  <div><dt>Accuracy</dt><dd>{meta['test_accuracy_overall']:.1%}</dd></div>
  <div><dt>Top-3 accuracy</dt><dd>{meta['test_top3_accuracy']:.1%}</dd></div>
  <div><dt>Macro ROC AUC</dt><dd>{meta['roc_auc_macro']:.3f}</dd></div>
</dl>
<div class="ss-side-note">The floor is the majority-class baseline: always answering the most
common category scores <b>33.2%</b>. Anything below that is not learning anything.</div>
<div class="ss-side-h" style="margin-top:26px">The routing bar</div>
<dl class="ss-facts">
  <div><dt>Chosen on validation</dt><dd>{threshold:.3f}</dd></div>
  <div><dt>Routed on test</dt><dd>{meta['test_coverage_at_threshold']:.1%}</dd></div>
  <div><dt>Right on those</dt><dd>{meta['test_accuracy_on_routed']:.1%}</dd></div>
</dl>
<div class="ss-side-note">A complaint above the bar goes straight to a desk. Below it, a person
decides, with the top three as suggestions.</div>
<div class="ss-side-h" style="margin-top:26px">The data</div>
<div class="ss-side-note">I Change My City complaints log 2019-2022, Janaagraha, published by
OpenCity, CC BY-SA. Bengaluru, in English.<br><br>The complaint history is not shipped with this
app: the reports are real and contain personal details.</div>""",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------- tabs
st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["Routing trade-off", "Every model", "What the categories look like"])

with tab1:
    curve = sorted(
        (float(r["auto_routed_share"]), float(r["accuracy_on_routed"]))
        for r in meta["routing_curve"]
    )
    end = [a for sh, a in curve if abs(sh - 1.0) < 1e-9][0]
    cov = float(meta["test_coverage_at_threshold"])
    acc = float(meta["test_accuracy_on_routed"])

    W, H = 520, 300
    L, R, T, B = 46, 16, 18, 44
    pw, ph = W - L - R, H - T - B
    x0, x1 = 0.25, 1.0
    y0, y1 = 0.75, 0.98

    def sx(v):
        return L + (v - x0) / (x1 - x0) * pw

    def sy(v):
        return T + (y1 - v) / (y1 - y0) * ph

    grid = ""
    for tick in (0.80, 0.85, 0.90, 0.95):
        yy = sy(tick)
        grid += (f"<line x1='{L}' y1='{yy:.1f}' x2='{L + pw}' y2='{yy:.1f}' "
                 f"stroke='#eef0f2' stroke-width='1'/>"
                 f"<text x='{L - 9}' y='{yy + 4:.1f}' text-anchor='end' font-size='12' "
                 f"fill='#98a2b3'>{tick:.0%}</text>")
    xticks = ""
    for tick in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        xx = sx(tick)
        xticks += (f"<text x='{xx:.1f}' y='{T + ph + 20}' text-anchor='middle' font-size='12' "
                   f"fill='#98a2b3'>{tick:.0%}</text>")
    pts = " ".join(f"{sx(s):.1f},{sy(a):.1f}" for s, a in curve)
    cx, cy = sx(cov), sy(acc)
    ex, ey = sx(1.0), sy(end)
    chart = f"""<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img"
 aria-label="Accuracy on automatically routed complaints against the share routed">
  {grid}{xticks}
  <line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="#e4e7ec" stroke-width="1"/>
  <polyline points="{pts}" fill="none" stroke="#14532d" stroke-width="2.2"
    stroke-linejoin="round" stroke-linecap="round"/>
  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{T + ph}" stroke="#14171a"
    stroke-width="1" stroke-dasharray="3 3" opacity="0.45"/>
  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="8.5" fill="#f4b942" stroke="#14171a" stroke-width="2"/>
  <circle cx="{ex:.1f}" cy="{ey:.1f}" r="3.6" fill="#fff" stroke="#14532d" stroke-width="2"/>
  <text x="{L + pw / 2:.1f}" y="{H - 6}" text-anchor="middle" font-size="12" fill="#667085">
    share of complaints routed automatically</text>
  <text x="12" y="{T + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="#667085"
    transform="rotate(-90 12 {T + ph / 2:.1f})">accuracy on those</text>
</svg>"""
    st.markdown(f"<div class='ss-chart'>{chart}</div>", unsafe_allow_html=True)
    st.markdown(
        f"""<div class='ss-legend'><span class='lg'><i class='dot chosen'></i>our bar:
{cov:.1%} of complaints routed at {acc:.1%} accuracy</span>
<span class='lg'><i class='dot hollow'></i>route everything: {end:.1%}</span></div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='ss-side-note' style='text-align:center;max-width:520px;margin:10px auto 0 auto'>"
        f"The point we stand behind is marked: <b>{cov:.1%}</b> of complaints routed at "
        f"<b>{acc:.1%}</b> accuracy, at a confidence bar of <b>{threshold:.3f}</b>. Route every "
        f"complaint and accuracy falls to {meta['test_accuracy_overall']:.1%}.</div>",
        unsafe_allow_html=True,
    )

with tab2:
    scores = pd.DataFrame(meta["model_scores"]).sort_values("f1_macro", ascending=False)
    best = scores.iloc[0]["model"]
    body = ""
    for _, r in scores.iterrows():
        cls = " class='best'" if r["model"] == best else ""
        body += (f"<tr{cls}><td>{r['model']}</td><td class='num'>{r['week']}</td>"
                 f"<td class='num'>{r['accuracy']:.3f}</td>"
                 f"<td class='num'>{r['f1_macro']:.3f}</td>"
                 f"<td class='num'>{r['train_accuracy']:.3f}</td></tr>")
    st.markdown(
        f"""<table class="ss-table">
<thead><tr><th>Model</th><th class="num">Week</th><th class="num">Accuracy</th>
<th class="num">Macro-F1</th><th class="num">Train acc.</th></tr></thead>
<tbody>{body}</tbody></table>
<div class="ss-side-note" style="margin-top:12px">The decision tree scores 0.989 on the rows it was
trained on and 0.738 on rows it has never seen. That gap is what overfitting looks like, and it is
why we do not report training accuracy as a result.</div>""",
        unsafe_allow_html=True,
    )

with tab3:
    counts = pd.Series(meta["class_counts"]).sort_values(ascending=False)
    biggest = float(counts.iloc[0])
    bars = ""
    for name, n in counts.items():
        bars += (f"<div class='ss-bar-row'><span>{name}</span><span>{n:,}</span>"
                 f"<i><b style='width:{n / biggest * 100:.1f}%'></b></i></div>")
    st.markdown(
        f"""<div class="ss-label">Complaints per category in the training data</div>
{bars}
<div class="ss-side-note" style="margin-top:12px">The top two categories are
{counts.iloc[:2].sum() / counts.sum():.1%} of all complaints. That imbalance is why the baseline is
33% and why macro-F1, which weights every category equally, is the metric we report.</div>""",
        unsafe_allow_html=True,
    )
