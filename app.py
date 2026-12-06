"""Streamlit app: emotion of every clip of a transcribed Urdu podcast episode.
Model: frozen LaBSE (mean pooling) + MLP trained on human labels (12 classes). CPU only.
Input CSV needs the columns  start_s  and  transcript.   Only code + weights live in this repo (no data)."""
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from utils import REQUIRED, clean_input, emotion_shares, is_unreadable, validate_columns

st.set_page_config(page_title="Urdu podcast emotions", page_icon="🎙️", layout="wide")
torch.set_num_threads(2)
CKPT = Path(__file__).parent / "emotion_model.pt"
UNREADABLE = "unreadable (no text)"
BATCH = 16


# ----------------------------------------------------------------------------- model loading (cached: loaded once)
def build_classifier(ck):
    d, n_cls = int(ck["d"]), len(ck["classes"])
    if ck["kind"] == "lr":
        return nn.Linear(d, n_cls)
    layers, prev = [], d
    for h in ck["hidden"]:
        layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(float(ck["dropout"]))]
        prev = h
    return nn.Sequential(*layers, nn.Linear(prev, n_cls))


@st.cache_resource(show_spinner="Loading the classifier and the LaBSE encoder (first start downloads ~1.9 GB)...")
def load_all():
    try:
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    except Exception:                       # older torch / unusual objects in the checkpoint
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    clf = build_classifier(ck)
    clf.load_state_dict(ck["state_dict"])
    clf.eval()
    name, rev = ck["enc"], ck.get("enc_revision")
    try:
        tok = AutoTokenizer.from_pretrained(name, revision=rev)
        enc = AutoModel.from_pretrained(name, revision=rev, dtype=torch.float16)
    except TypeError:                       # transformers < 4.56 has no `dtype` argument
        enc = AutoModel.from_pretrained(name, revision=rev, torch_dtype=torch.float16)
    except Exception:                       # pinned commit not reachable -> latest
        tok = AutoTokenizer.from_pretrained(name)
        enc = AutoModel.from_pretrained(name, dtype=torch.float16)
    # Memory trick (Streamlit Cloud has ~2.7 GB): the word-embedding table is ~80% of LaBSE's weights.
    # Keep ONLY that table in fp16 (the notebook also embedded in fp16) and run everything else in fp32.
    table = enc.embeddings.word_embeddings
    for m in enc.modules():
        if m is table:
            continue
        for p in m.parameters(recurse=False):
            p.data = p.data.float()
    table.register_forward_hook(lambda mod, inp, out: out.float())
    enc.eval()
    return ck, clf, tok, enc


@torch.inference_mode()
def embed(texts, tok, enc, max_len, progress=None):
    """Mean-pooled last_hidden_state over the attention mask (same as the notebook), length-sorted batches."""
    order = np.argsort([len(t) for t in texts], kind="mergesort")
    out = np.zeros((len(texts), enc.config.hidden_size), np.float32)
    for i in range(0, len(texts), BATCH):
        idx = order[i:i + BATCH]
        b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        h = enc(**b).last_hidden_state.float()
        m = b["attention_mask"].unsqueeze(-1).float()
        out[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy()
        if progress:
            progress(min(i + BATCH, len(texts)), len(texts))
    return out


def predict(X, ck, clf):
    mu, sd = ck["mu"].numpy(), ck["sd"].numpy()
    with torch.inference_mode():
        logits = clf(torch.tensor((X - mu) / sd, dtype=torch.float32))
        logp = torch.log_softmax(logits, 1)
        tau = float(ck.get("logit_adjust_tau", 0.0))
        if tau:
            logp = logp - tau * torch.log(ck["train_prior"].float().clamp(min=1e-12))
        P = torch.softmax(logp, 1).numpy()
    return P


# ----------------------------------------------------------------------------- UI
st.title("🎙️ Emotion in Urdu podcasts")
st.caption("Upload a CSV of a transcribed podcast episode. A frozen LaBSE encoder + a PyTorch MLP trained on human-labelled "
           "clips predicts one of 12 emotions per clip, then shows how emotions change over the episode.")

with st.expander("Input format", expanded=False):
    st.markdown("CSV with at least **`start_s`** (clip start in seconds) and **`transcript`** (Urdu text). Other columns are kept.")

up = st.file_uploader("Episode CSV", type=["csv"])
if up is None:
    st.info("Waiting for a CSV file.")
    st.stop()

try:
    raw = pd.read_csv(up, encoding="utf-8-sig")
except Exception as e:
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()

missing = validate_columns(raw)
if missing:
    st.error(f"Missing required column(s): {', '.join(missing)}. Found columns: {', '.join(map(str, raw.columns))}. "
             f"The CSV must contain {' and '.join(REQUIRED)}.")
    st.stop()

df, n_dropped = clean_input(raw)
if n_dropped:
    st.warning(f"{n_dropped} row(s) had a non-numeric start_s and were ignored.")
if df.empty:
    st.error("No usable rows after cleaning.")
    st.stop()
if len(df) > 600:
    st.warning(f"{len(df)} clips is much longer than a normal episode (~150); processing may be slow.")

if st.button("Predict emotions", type="primary"):
    t0 = time.time()
    bar = st.progress(0.0, text="Loading model...")
    ck, clf, tok, enc = load_all()
    classes = list(ck["classes"])
    df["unreadable"] = df["transcript"].map(is_unreadable)
    ok = ~df["unreadable"].values
    df["emotion"] = UNREADABLE
    df["confidence"] = np.nan
    if ok.any():
        texts = df.loc[ok, "transcript"].tolist()
        X = embed(texts, tok, enc, int(ck["max_len"]),
                  progress=lambda a, b: bar.progress(a / b, text=f"Embedding clips {a}/{b}"))
        P = predict(X, ck, clf)
        df.loc[ok, "emotion"] = [classes[i] for i in P.argmax(1)]
        df.loc[ok, "confidence"] = P.max(1).round(3)
    bar.progress(1.0, text="Done")
    st.session_state["result"] = (df, classes, time.time() - t0)

if "result" not in st.session_state:
    st.stop()

res, classes, secs = st.session_state["result"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Clips", len(res))
c2.metric("Duration (min)", f"{res['t_min'].max():.0f}")
c3.metric("Readable clips", int((~res["unreadable"]).sum()))
c4.metric("Processing time", f"{secs:.0f} s")
if (~res["unreadable"]).sum() < len(res):
    st.caption(f"{int(res['unreadable'].sum())} clip(s) have empty or corrupted text and are labelled “{UNREADABLE}”.")

st.subheader("1. Predicted emotion per clip")
cols = [c for c in ["start_s", "speaker", "transcript", "emotion", "confidence"] if c in res.columns]
st.dataframe(res[cols], use_container_width=True, height=320)
st.download_button("⬇️ Download predictions (CSV)", res[cols].to_csv(index=False).encode("utf-8-sig"),
                   file_name="predicted_emotions.csv", mime="text/csv")

st.subheader("2. Emotion trends (share of each emotion per 5-minute bin)")
sh = emotion_shares(res, classes)
if sh.empty:
    st.info("No readable clips to plot.")
else:
    view = st.radio("Show", ["All emotions", "Without neutral"], horizontal=True)
    sh_v = sh if view == "All emotions" else sh[sh["emotion"] != "neutral"]
    chart = (alt.Chart(sh_v).mark_line(point=True)
             .encode(x=alt.X("minute:Q", title="minutes from start (bin centre)"),
                     y=alt.Y("share:Q", title="share of clips", scale=alt.Scale(domain=[0, 1])),
                     color=alt.Color("emotion:N", sort=classes, title="emotion"),
                     tooltip=["minute", "emotion", alt.Tooltip("share:Q", format=".2f"), "n_clips"])
             .properties(height=380).interactive())
    st.altair_chart(chart, use_container_width=True)

st.subheader("3. Per-clip emotion timeline")
tl = res[~res["unreadable"]].copy()
if not tl.empty:
    tl["snippet"] = tl["transcript"].str.slice(0, 80)
    tchart = (alt.Chart(tl).mark_circle(size=60)
              .encode(x=alt.X("t_min:Q", title="minutes from start"),
                      y=alt.Y("emotion:N", sort=classes, title=None),
                      color=alt.Color("emotion:N", sort=classes, legend=None),
                      tooltip=["t_min", "emotion", "confidence", "snippet"])
              .properties(height=360).interactive())
    st.altair_chart(tchart, use_container_width=True)
st.caption("Model: frozen LaBSE + MLP (12 emotions), trained on human-annotated clips; macro-F1 on held-out episodes is ~0.18 "
           "(12 classes), so treat single-clip predictions as weak signals and look at trends.")
