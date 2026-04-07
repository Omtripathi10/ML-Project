# =============================================================================
# app.py  —  DGNN Intrusion Detection System  (Single-File, All-in-One)
# Paper: "Malware Detection Using Dynamic GNNs" (Kulkarni & O'Shaughnessy, TU Dublin)
# Run:  streamlit run app.py
# =============================================================================

import streamlit as st
import time, threading, json, os, logging, subprocess
from datetime import datetime
from collections import Counter, deque

import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
import plotly.graph_objects as go
import plotly.express as px
import psutil

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
THRESHOLD        = 0.85
MODEL_PATH       = "model.pth"
ENCODER_PATH     = "api_encoder.pkl"
DATASET_PATH     = "dataset.csv"
HIDDEN_CHANNELS  = 128
EPOCHS           = 10
BATCH_SIZE       = 32
LR               = 0.001
LOG_FILE         = "ids_log.txt"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE BOOTSTRAP
# ─────────────────────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "conf_history":  [],
        "alerts":        [],
        "scanned":       0,
        "threats":       0,
        "live_running":  False,
        "train_metrics": None,
        "train_log":     [],
        "model_ready":   False,
        "test_graphs":   [],
        "replay_idx":    0,
        "pid_buffer":    deque(maxlen=30),   # rolling PID window
        "api_window":    deque(maxlen=100),  # rolling API window for live demo
        "vocab_size":    0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 1 — DATA LOADER  (Kulkarni §3.2 — balanced undersampling, 70/30 split)
# ─────────────────────────────────────────────────────────────────────────────
def load_and_preprocess(path: str = DATASET_PATH):
    df = pd.read_csv(path)

    malware   = df[df["malware"] == 1]
    goodware  = df[df["malware"] == 0]

    # Balance: undersample majority
    n = min(len(malware), len(goodware))
    mal_down = resample(malware,  replace=False, n_samples=n, random_state=42)
    goo_down = resample(goodware, replace=False, n_samples=n, random_state=42)
    balanced = pd.concat([mal_down, goo_down]).sample(frac=1, random_state=42)

    api_cols = [c for c in balanced.columns if c.startswith("t")]

    all_apis = [str(v) for v in balanced[api_cols].values.flatten() if pd.notna(v)]
    all_apis.append("<UNK>")

    le = LabelEncoder()
    le.fit(all_apis)
    joblib.dump(le, ENCODER_PATH)

    train_df, test_df = train_test_split(
        balanced, test_size=0.30, random_state=42, stratify=balanced["malware"]
    )
    return train_df, test_df, api_cols, le

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 2 — GRAPH BUILDER  (7 structural + temporal features, §3.3)
# ─────────────────────────────────────────────────────────────────────────────
def sequence_to_graph(sequence, le, known_classes, label=None):
    raw = [str(s).strip() for s in sequence if pd.notna(s)]
    if len(raw) < 2:
        return None

    encoded = [
        le.transform([a if a in known_classes else "<UNK>"])[0]
        for a in raw
    ]
    seq_len = len(encoded)
    unique  = list(dict.fromkeys(encoded))          # preserve order, deduplicate
    nmap    = {n: i for i, n in enumerate(unique)}

    in_deg   = Counter()
    out_deg  = Counter()
    selfloop = {}
    edges    = []

    for i in range(seq_len - 1):
        s, d = encoded[i], encoded[i + 1]
        edges.append([nmap[s], nmap[d]])
        out_deg[s] += 1
        in_deg[d]  += 1
        if s == d:
            selfloop[s] = 1.0

    if not edges:
        return None

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    counts     = Counter(encoded)
    rev_enc    = list(reversed(encoded))

    feats = []
    for n in unique:
        f1 = n
        f2 = counts[n]   / seq_len                            # frequency
        f3 = in_deg[n]   / seq_len                            # in-degree
        f4 = out_deg[n]  / seq_len                            # out-degree
        f5 = selfloop.get(n, 0.0)                             # self-loop flag
        f6 = encoded.index(n)          / seq_len              # first appearance
        f7 = (seq_len - 1 - rev_enc.index(n)) / seq_len      # last appearance
        feats.append([f1, f2, f3, f4, f5, f6, f7])

    x = torch.tensor(feats, dtype=torch.float)
    y = torch.tensor([float(label)], dtype=torch.float) if label is not None else None
    return Data(x=x, edge_index=edge_index, y=y)

def build_graphs(df, api_cols, le, known_classes, progress_cb=None):
    graphs, labels = [], []
    total = len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        seq = [row[c] for c in api_cols]
        g   = sequence_to_graph(seq, le, known_classes, label=row["malware"])
        if g:
            graphs.append(g)
            labels.append(int(row["malware"]))
        if progress_cb and i % 50 == 0:
            progress_cb(i / total)
    return graphs, labels

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 3 — DGNN MODEL  (3-layer GCN + embedding, §3.4)
# ─────────────────────────────────────────────────────────────────────────────
class MalwareDGNN(nn.Module):
    def __init__(self, vocab_size: int, hidden: int = 128):
        super().__init__()
        emb_dim       = hidden - 6          # embed dim + 6 continuous = hidden
        self.emb      = nn.Embedding(vocab_size, emb_dim)
        self.conv1    = GCNConv(hidden, hidden)
        self.conv2    = GCNConv(hidden, hidden)
        self.conv3    = GCNConv(hidden, hidden)
        self.lin1     = nn.Linear(hidden,      hidden // 2)
        self.lin2     = nn.Linear(hidden // 2, hidden // 4)
        self.out      = nn.Linear(hidden // 4, 1)

    def forward(self, x, edge_index, batch):
        ids   = x[:, 0].long()
        cont  = x[:, 1:]
        x     = torch.cat([self.emb(ids), cont], dim=1)

        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, 0.3, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, 0.3, training=self.training)
        x = F.relu(self.conv3(x, edge_index))

        x = global_mean_pool(x, batch)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, 0.3, training=self.training)
        x = F.relu(self.lin2(x))
        return self.out(x)

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 4 — SELF-HEALING FRAMEWORK  (§3.6 — triggers at >= 0.85)
# ─────────────────────────────────────────────────────────────────────────────
class SelfHealingFramework:
    def __init__(self, threshold: float = THRESHOLD):
        self.threshold = threshold

    def respond(self, prob: float, pid: int, process_name: str = "unknown") -> list[str]:
        logs = []
        if prob < self.threshold:
            logs.append(f"[OK] {process_name} (PID {pid}) — confidence {prob:.2%} — BENIGN")
            return logs

        logs.append(f"[ALERT] MALWARE DETECTED — {process_name} PID {pid} — conf {prob:.2%}")
        logging.warning(logs[-1])

        try:
            proc = psutil.Process(pid)
            proc.suspend()
            logs.append(f"[ACTION] Suspended PID {pid}")

            for conn in proc.connections(kind="inet"):
                if conn.status == "ESTABLISHED" and conn.raddr:
                    ip = conn.raddr.ip
                    self._block_ip(ip)
                    logs.append(f"[ACTION] Blocked remote IP {ip}")

            proc.terminate()
            proc.wait(timeout=3)
            logs.append(f"[ACTION] Terminated PID {pid}")

        except psutil.NoSuchProcess:
            logs.append(f"[WARN] PID {pid} already exited before action")
        except psutil.AccessDenied:
            logs.append(f"[WARN] Access denied for PID {pid} — run with sudo for full healing")
        except Exception as e:
            logs.append(f"[ERROR] Healing error: {e}")

        for l in logs:
            logging.info(l)
        return logs

    @staticmethod
    def _block_ip(ip: str):
        # Linux iptables (WSL2 environment)
        cmd = f"sudo iptables -A OUTPUT -d {ip} -j DROP 2>/dev/null || true"
        subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 5 — INFERENCE ENGINE  (stateless, called per-sequence)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_encoder():
    """Load trained model + encoder. Returns (model, le, known_classes) or None."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        return None, None, None
    try:
        le            = joblib.load(ENCODER_PATH)
        known_classes = set(le.classes_)
        vocab_size    = len(le.classes_)
        model         = MalwareDGNN(vocab_size=vocab_size, hidden=HIDDEN_CHANNELS)
        state         = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model, le, known_classes
    except Exception as e:
        st.error(f"Model load failed: {e}")
        return None, None, None

def infer_sequence(sequence: list, model, le, known_classes) -> float:
    """Return malware probability [0, 1] for a given API call sequence."""
    g = sequence_to_graph(sequence, le, known_classes, label=None)
    if g is None:
        return 0.0
    model.eval()
    with torch.no_grad():
        batch = torch.zeros(g.x.size(0), dtype=torch.long)
        logit = model(g.x, g.edge_index, batch)
        prob  = torch.sigmoid(logit).item()
    return prob

# ─────────────────────────────────────────────────────────────────────────────
# MODULE 6 — TRAINING PIPELINE  (run inside Streamlit thread)
# ─────────────────────────────────────────────────────────────────────────────
def run_training(progress_bar, status_text, log_box):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.session_state["train_log"] = []

    def log(msg):
        st.session_state["train_log"].append(msg)
        log_box.code("\n".join(st.session_state["train_log"][-20:]), language="")

    log("Loading & balancing dataset...")
    train_df, test_df, api_cols, le = load_and_preprocess(DATASET_PATH)
    known_classes = set(le.classes_)
    vocab_size    = len(le.classes_)
    st.session_state["vocab_size"] = vocab_size
    log(f"Train: {len(train_df)} | Test: {len(test_df)} | Vocab: {vocab_size}")

    log("Building training graphs (7 features per node)...")
    train_graphs, _ = build_graphs(train_df, api_cols, le, known_classes,
                                   progress_cb=lambda p: progress_bar.progress(p * 0.4))
    log(f"Training graphs built: {len(train_graphs)}")

    log("Building test graphs...")
    test_graphs, test_labels = build_graphs(test_df, api_cols, le, known_classes,
                                             progress_cb=lambda p: progress_bar.progress(0.4 + p * 0.1))
    st.session_state["test_graphs"]  = test_graphs
    st.session_state["test_labels"]  = test_labels
    log(f"Test graphs built:  {len(test_graphs)}")

    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    model        = MalwareDGNN(vocab_size=vocab_size, hidden=HIDDEN_CHANNELS).to(device)
    optimizer    = torch.optim.Adam(model.parameters(), lr=LR)
    criterion    = nn.BCEWithLogitsLoss()

    log(f"Training on {device} — {EPOCHS} epochs...")
    epoch_metrics = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out   = model(batch.x, batch.edge_index, batch.batch).view(-1)
            loss  = criterion(out, batch.y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds       = (torch.sigmoid(out) > 0.5).float()
            correct    += (preds == batch.y).sum().item()
            total      += batch.y.size(0)

        acc   = 100.0 * correct / total if total else 0.0
        avg_l = total_loss / len(train_loader) if train_loader else 0.0
        epoch_metrics.append({"epoch": epoch + 1, "loss": avg_l, "acc": acc})

        msg = f"Epoch {epoch+1:02d}/{EPOCHS}  Loss={avg_l:.4f}  Acc={acc:.2f}%"
        log(msg)
        progress_bar.progress(0.5 + (epoch + 1) / EPOCHS * 0.35)

    # ── Evaluation on test set
    log("Evaluating on held-out test set...")
    model.eval()
    test_loader   = DataLoader(test_graphs, batch_size=BATCH_SIZE, shuffle=False)
    all_probs, all_preds, all_labels = [], [], []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out   = model(batch.x, batch.edge_index, batch.batch).view(-1)
            probs = torch.sigmoid(out).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            lbls  = batch.y.cpu().numpy().astype(int)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(lbls)

    acc  = accuracy_score(all_labels,  all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec  = recall_score(all_labels,    all_preds, zero_division=0)
    f1   = f1_score(all_labels,        all_preds, zero_division=0)
    try:
        roc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        roc = float("nan")

    cm = confusion_matrix(all_labels, all_preds).tolist()

    metrics = {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1":        round(f1,   4),
        "roc_auc":   round(roc,  4),
        "confusion_matrix": cm,
        "epoch_metrics":    epoch_metrics,
    }
    # Save metrics JSON
    with open("metrics.json", "w") as fp:
        json.dump(metrics, fp, indent=2)

    # Save model
    torch.save(model.state_dict(), MODEL_PATH)
    log(f"Model saved -> {MODEL_PATH}")
    log(f"Encoder saved -> {ENCODER_PATH}")
    log("─" * 40)
    log(f"  Accuracy  : {acc:.4f}")
    log(f"  Precision : {prec:.4f}")
    log(f"  Recall    : {rec:.4f}")
    log(f"  F1-Score  : {f1:.4f}")
    log(f"  ROC-AUC   : {roc:.4f}")
    log("─" * 40)
    log("Training complete!")

    st.session_state["train_metrics"] = metrics
    st.session_state["model_ready"]   = True

    progress_bar.progress(1.0)
    status_text.success("Training complete! Switch to the Live Demo or Dashboard tab.")

    # Invalidate cached model so it reloads the new weights
    load_model_and_encoder.clear()

# ─────────────────────────────────────────────────────────────────────────────
# KNOWN API SEQUENCES FOR LIVE DEMO
# ─────────────────────────────────────────────────────────────────────────────
DEMO_BEHAVIORS = {
    "Web Browsing (Benign)": [
        "LdrLoadDll", "LdrGetProcedureAddress", "NtCreateFile", "NtReadFile",
        "NtClose", "NtCreateSection", "NtMapViewOfSection", "NtQuerySystemInformation",
        "NtCreateFile", "NtReadFile", "NtClose"
    ],
    "File Copy (Benign)": [
        "NtCreateFile", "NtReadFile", "NtCreateFile", "NtWriteFile",
        "NtClose", "NtQueryInformationFile", "NtSetInformationFile", "NtClose"
    ],
    "Ransomware Encryption (MALICIOUS)": [
        "NtOpenFile", "NtReadFile", "NtWriteFile", "NtProtectVirtualMemory",
        "NtAllocateVirtualMemory", "NtWriteVirtualMemory", "NtCreateThreadEx",
        "NtOpenFile", "NtReadFile", "NtWriteFile", "NtSetInformationFile",
        "NtOpenFile", "NtReadFile", "NtWriteFile", "NtDeleteFile",
    ],
    "Keylogger / Spyware (MALICIOUS)": [
        "NtOpenProcess", "NtReadVirtualMemory", "NtWriteVirtualMemory",
        "NtAllocateVirtualMemory", "NtCreateThreadEx", "NtOpenFile",
        "NtWriteFile", "NtQuerySystemInformation", "NtSetSystemInformation",
    ],
    "Lateral Movement (MALICIOUS)": [
        "NtOpenProcess", "NtAllocateVirtualMemory", "NtWriteVirtualMemory",
        "NtCreateThreadEx", "NtConnectPort", "NtCreateFile",
        "NtWriteFile", "NtDeviceIoControlFile", "NtOpenProcess",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# REPLAY ENGINE — streams test-set samples into the dashboard in real time
# ─────────────────────────────────────────────────────────────────────────────
def _replay_worker(model, le, known_classes, healer, stop_event):
    """Background thread: replay test graphs one-by-one, updating session state."""
    graphs  = st.session_state.get("test_graphs", [])
    labels  = st.session_state.get("test_labels", [])
    idx     = st.session_state.get("replay_idx", 0)
    n       = len(graphs)
    if n == 0:
        return

    model.eval()
    while not stop_event.is_set():
        g   = graphs[idx % n]
        lbl = labels[idx % n]

        with torch.no_grad():
            batch = torch.zeros(g.x.size(0), dtype=torch.long)
            logit = model(g.x, g.edge_index, batch)
            prob  = torch.sigmoid(logit).item()

        ts  = datetime.now().strftime("%H:%M:%S")
        classification = "MALWARE" if prob >= THRESHOLD else "BENIGN"

        st.session_state["conf_history"].append(round(prob, 4))
        if len(st.session_state["conf_history"]) > 200:
            st.session_state["conf_history"].pop(0)

        st.session_state["scanned"] += 1
        if prob >= THRESHOLD:
            st.session_state["threats"] += 1
            heal_logs = healer.respond(prob, os.getpid(), "replay_sample")
            for hl in heal_logs:
                st.session_state["alerts"].append({"time": ts, "log": hl})
        else:
            st.session_state["alerts"].append({
                "time": ts,
                "log":  f"[OK] Sample #{idx % n} | conf={prob:.2%} | TRUE={lbl} | {classification}"
            })

        if len(st.session_state["alerts"]) > 100:
            st.session_state["alerts"] = st.session_state["alerts"][-100:]

        idx += 1
        st.session_state["replay_idx"] = idx
        time.sleep(0.8)

# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DGNN IDS — Kulkarni & O'Shaughnessy",
    page_icon="[IDS]",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS
st.markdown("""
<style>
  [data-testid="stSidebar"]       { background: #0d1117; }
  .metric-card { background:#161b22; border:1px solid #30363d;
                 border-radius:8px; padding:16px; text-align:center; }
  .metric-val  { font-size:2rem; font-weight:700; color:#58a6ff; }
  .metric-lbl  { font-size:.8rem; color:#8b949e; margin-top:4px; }
  .alert-mal   { background:#3d1515; border-left:4px solid #f85149;
                 padding:8px 12px; border-radius:4px; margin:4px 0;
                 font-family:monospace; font-size:.8rem; color:#f85149; }
  .alert-ok    { background:#0d2415; border-left:4px solid #3fb950;
                 padding:8px 12px; border-radius:4px; margin:4px 0;
                 font-family:monospace; font-size:.8rem; color:#3fb950; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar
with st.sidebar:
    st.markdown("## DGNN-IDS Control")
    st.markdown("---")
    st.markdown(f"**WSL IP:** `172.24.75.140`")
    st.markdown(f"**Threshold:** `{THRESHOLD}`")
    st.markdown(f"**Model:** `{MODEL_PATH}`")
    st.markdown(f"**Dataset:** `{DATASET_PATH}`")
    st.markdown(f"**Epochs:** `{EPOCHS}` | **Batch:** `{BATCH_SIZE}`")
    st.markdown("---")
    model_exists   = os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH)
    metrics_exists = os.path.exists("metrics.json")
    st.markdown(f"**Model saved:** {'YES' if model_exists else 'NO — train first'}")
    st.markdown(f"**Metrics saved:** {'YES' if metrics_exists else 'NO'}")
    if metrics_exists and st.session_state["train_metrics"] is None:
        with open("metrics.json") as f:
            st.session_state["train_metrics"] = json.load(f)
        st.session_state["model_ready"] = True

# ── Tabs
tab_train, tab_demo, tab_dash = st.tabs([
    "Train & Evaluate",
    "Live Demo Inference",
    "Monitoring Dashboard",
])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — TRAIN & EVALUATE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_train:
    st.title("DGNN Training Pipeline")
    st.markdown("""
    **Architecture:** 3-layer GCN with API embedding + 6 structural features  
    **Paper:** *Malware Detection Using Dynamic GNNs* (Kulkarni & O'Shaughnessy, TU Dublin)  
    **Dataset:** IEEE API Sequencing | 100 timesteps | Balanced via undersampling
    """)
    st.divider()

    if not os.path.exists(DATASET_PATH):
        st.error(f"dataset.csv not found at `{os.getcwd()}/{DATASET_PATH}`")
        st.stop()

    if st.button("Start Training", type="primary", use_container_width=True):
        prog  = st.progress(0.0, text="Initializing...")
        stat  = st.empty()
        logs  = st.empty()
        run_training(prog, stat, logs)
        st.rerun()

    # Show results if available
    metrics = st.session_state.get("train_metrics")
    if metrics:
        st.divider()
        st.subheader("Evaluation Results (30% Held-Out Test Set)")

        c1, c2, c3, c4, c5 = st.columns(5)
        for col, (name, key, color) in zip(
            [c1, c2, c3, c4, c5],
            [
                ("Accuracy",  "accuracy",  "#58a6ff"),
                ("Precision", "precision", "#3fb950"),
                ("Recall",    "recall",    "#d29922"),
                ("F1-Score",  "f1",        "#a371f7"),
                ("ROC-AUC",   "roc_auc",   "#f78166"),
            ]
        ):
            col.markdown(f"""
            <div class="metric-card">
              <div class="metric-val" style="color:{color}">{metrics[key]:.4f}</div>
              <div class="metric-lbl">{name}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Epoch curve
        em = metrics.get("epoch_metrics", [])
        if em:
            edf = pd.DataFrame(em)
            col_a, col_b = st.columns(2)
            with col_a:
                fig = px.line(edf, x="epoch", y="loss", title="Training Loss",
                              template="plotly_dark", color_discrete_sequence=["#f85149"])
                st.plotly_chart(fig, use_container_width=True)
            with col_b:
                fig = px.line(edf, x="epoch", y="acc", title="Training Accuracy (%)",
                              template="plotly_dark", color_discrete_sequence=["#3fb950"])
                st.plotly_chart(fig, use_container_width=True)

        # Confusion matrix
        cm = metrics.get("confusion_matrix")
        if cm:
            st.subheader("Confusion Matrix")
            cm_df = pd.DataFrame(
                cm,
                index=["True: Benign", "True: Malware"],
                columns=["Pred: Benign", "Pred: Malware"]
            )
            fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues",
                            template="plotly_dark",
                            title="Confusion Matrix — Test Set")
            st.plotly_chart(fig, use_container_width=True)

        st.success(f"Artifacts saved: `{MODEL_PATH}`, `{ENCODER_PATH}`, `metrics.json`")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — LIVE DEMO INFERENCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_demo:
    st.title("Live Inference Demo")
    st.markdown("""
    Select a pre-loaded behavioral scenario **or** enter a custom API call sequence.
    The DGNN model runs **real inference** — same model weights as trained on `dataset.csv`.
    """)

    model_obj, le_obj, kc_obj = load_model_and_encoder()

    if model_obj is None:
        st.warning("No trained model found. Please run **Train & Evaluate** first.")
    else:
        st.success(f"Model loaded: `{MODEL_PATH}` | Vocab size: `{len(le_obj.classes_)}`")
        healer = SelfHealingFramework(threshold=THRESHOLD)

        mode = st.radio(
            "Input mode:",
            ["Pre-loaded Scenario", "Custom API Sequence"],
            horizontal=True
        )

        if mode == "Pre-loaded Scenario":
            scenario = st.selectbox("Select behavior:", list(DEMO_BEHAVIORS.keys()))
            seq      = DEMO_BEHAVIORS[scenario]
            st.code(" -> ".join(seq), language="")
            if st.button("Run Inference", type="primary"):
                with st.spinner("Running DGNN inference..."):
                    prob = infer_sequence(seq, model_obj, le_obj, kc_obj)
                    ts   = datetime.now().strftime("%H:%M:%S")

                col_r, col_g = st.columns([1, 2])
                with col_r:
                    verdict_color = "#f85149" if prob >= THRESHOLD else "#3fb950"
                    verdict_text  = "MALWARE" if prob >= THRESHOLD else "BENIGN"
                    st.markdown(f"""
                    <div class="metric-card" style="border-color:{verdict_color}">
                      <div class="metric-val" style="color:{verdict_color}">
                        {prob:.2%}
                      </div>
                      <div class="metric-lbl">Malware Confidence</div>
                      <div style="margin-top:8px;font-size:1.2rem;
                                  font-weight:700;color:{verdict_color}">
                        {verdict_text}
                      </div>
                    </div>""", unsafe_allow_html=True)

                with col_g:
                    gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=round(prob * 100, 2),
                        number={"suffix": "%", "font": {"size": 32}},
                        gauge={
                            "axis": {"range": [0, 100], "tickfont": {"size": 10}},
                            "bar":  {"color": verdict_color},
                            "steps": [
                                {"range": [0,  85], "color": "#161b22"},
                                {"range": [85, 100], "color": "#3d1515"},
                            ],
                            "threshold": {
                                "line": {"color": "red", "width": 3},
                                "thickness": 0.75,
                                "value": 85
                            }
                        },
                        title={"text": "Threat Confidence Gauge"}
                    ))
                    gauge.update_layout(
                        paper_bgcolor="#0d1117",
                        font_color="#e6edf3",
                        height=280,
                        margin=dict(t=40, b=10, l=20, r=20)
                    )
                    st.plotly_chart(gauge, use_container_width=True)

                # Self-healing response
                heal_logs = healer.respond(prob, os.getpid(), scenario)
                st.subheader("Self-Healing Response Logs")
                for hl in heal_logs:
                    css_class = "alert-mal" if "ALERT" in hl or "ACTION" in hl else "alert-ok"
                    st.markdown(f'<div class="{css_class}">{hl}</div>',
                                unsafe_allow_html=True)

                # Update global state for dashboard
                st.session_state["conf_history"].append(round(prob, 4))
                st.session_state["scanned"] += 1
                if prob >= THRESHOLD:
                    st.session_state["threats"] += 1
                for hl in heal_logs:
                    st.session_state["alerts"].append({"time": ts, "log": hl})

        else:  # Custom sequence
            raw_input = st.text_area(
                "Enter API calls (comma or newline separated):",
                value="NtOpenFile, NtReadFile, NtWriteFile, NtProtectVirtualMemory",
                height=100
            )
            if st.button("Run Custom Inference", type="primary"):
                seq = [a.strip() for a in raw_input.replace("\n", ",").split(",") if a.strip()]
                if len(seq) < 2:
                    st.error("Need at least 2 API calls.")
                else:
                    prob = infer_sequence(seq, model_obj, le_obj, kc_obj)
                    ts   = datetime.now().strftime("%H:%M:%S")
                    verdict = "MALWARE" if prob >= THRESHOLD else "BENIGN"
                    st.metric("Malware Confidence", f"{prob:.2%}", delta=verdict)
                    st.session_state["conf_history"].append(round(prob, 4))
                    st.session_state["scanned"] += 1
                    if prob >= THRESHOLD:
                        st.session_state["threats"] += 1
                    st.session_state["alerts"].append({
                        "time": ts,
                        "log": f"Custom [{verdict}] conf={prob:.2%} seq_len={len(seq)}"
                    })

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — MONITORING DASHBOARD  (auto-replay from test set)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_dash:
    st.title("Real-Time Monitoring Dashboard")

    model_obj2, le_obj2, kc_obj2 = load_model_and_encoder()
    test_graphs = st.session_state.get("test_graphs", [])

    if model_obj2 is None:
        st.warning("Train the model first (Tab 1), then return here.")
    elif len(test_graphs) == 0:
        st.info("Test graphs not in memory. Re-run training or use the Live Demo tab to generate data.")
    else:
        healer2    = SelfHealingFramework(threshold=THRESHOLD)
        stop_event = threading.Event()

        col_ctl1, col_ctl2, col_ctl3 = st.columns(3)
        start_btn = col_ctl1.button("Start Auto-Replay", type="primary")
        stop_btn  = col_ctl2.button("Stop")
        clear_btn = col_ctl3.button("Clear History")

        if clear_btn:
            st.session_state["conf_history"] = []
            st.session_state["alerts"]       = []
            st.session_state["scanned"]      = 0
            st.session_state["threats"]      = 0
            st.session_state["replay_idx"]   = 0
            st.rerun()

        if start_btn and not st.session_state["live_running"]:
            st.session_state["live_running"] = True
            t = threading.Thread(
                target=_replay_worker,
                args=(model_obj2, le_obj2, kc_obj2, healer2, stop_event),
                daemon=True
            )
            t.start()

        if stop_btn:
            st.session_state["live_running"] = False
            stop_event.set()

        # ── Live status badge
        badge_color = "#3fb950" if st.session_state["live_running"] else "#8b949e"
        badge_text  = "LIVE" if st.session_state["live_running"] else "IDLE"
        st.markdown(f"""<span style="background:{badge_color};color:#0d1117;
          padding:3px 10px;border-radius:12px;font-size:.75rem;
          font-weight:700">{badge_text}</span>""", unsafe_allow_html=True)

        st.divider()

        # ── Metrics row
        m1, m2, m3, m4 = st.columns(4)
        scanned  = st.session_state["scanned"]
        threats  = st.session_state["threats"]
        benign   = scanned - threats
        th_rate  = (threats / scanned * 100) if scanned > 0 else 0.0

        for col, (val, lbl, clr) in zip(
            [m1, m2, m3, m4],
            [
                (scanned,          "APIs Analyzed",    "#58a6ff"),
                (threats,          "Threats Detected", "#f85149"),
                (benign,           "Benign Confirmed", "#3fb950"),
                (f"{th_rate:.1f}%", "Threat Rate",     "#d29922"),
            ]
        ):
            col.markdown(f"""
            <div class="metric-card">
              <div class="metric-val" style="color:{clr}">{val}</div>
              <div class="metric-lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Confidence chart + alert log
        chart_col, log_col = st.columns([3, 2])

        with chart_col:
            st.subheader("Live Confidence Flow")
            hist = st.session_state["conf_history"]
            if hist:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=hist, fill="tozeroy",
                    line=dict(color="#58a6ff", width=1.5),
                    fillcolor="rgba(88,166,255,0.12)",
                    name="Confidence"
                ))
                fig.add_hline(
                    y=THRESHOLD, line_dash="dash",
                    line_color="#f85149", line_width=1.5,
                    annotation_text=f"Threshold {THRESHOLD}",
                    annotation_font_color="#f85149"
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0d1117",
                    plot_bgcolor="#0d1117",
                    yaxis=dict(range=[0, 1], title="Confidence"),
                    xaxis_title="Sample Index",
                    height=320,
                    margin=dict(t=20, b=30, l=40, r=20),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

                # Distribution histogram
                fig2 = go.Figure()
                fig2.add_trace(go.Histogram(
                    x=hist, nbinsx=20,
                    marker_color="#58a6ff",
                    name="Distribution"
                ))
                fig2.add_vline(x=THRESHOLD, line_dash="dash", line_color="#f85149")
                fig2.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0d1117",
                    plot_bgcolor="#0d1117",
                    height=200,
                    margin=dict(t=10, b=30, l=40, r=20),
                    xaxis_title="Confidence",
                    yaxis_title="Count",
                )
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("No data yet — click Start Auto-Replay or use the Demo tab.")

        with log_col:
            st.subheader("Detection Log")
            alerts = st.session_state["alerts"]
            for alert in reversed(alerts[-15:]):
                is_bad    = "ALERT" in alert["log"] or "ACTION" in alert["log"] or "MALWARE" in alert["log"]
                css_class = "alert-mal" if is_bad else "alert-ok"
                st.markdown(
                    f'<div class="{css_class}">'
                    f'<b>{alert["time"]}</b><br>{alert["log"]}'
                    f'</div>',
                    unsafe_allow_html=True
                )

    # Auto-refresh only when live
    if st.session_state.get("live_running"):
        time.sleep(1.0)
        st.rerun()

