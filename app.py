"""
Streamlit dashboard for the ML-based Intrusion Detection System.

Run with:
    streamlit run app.py

Sections (tabs):
  1. Run Pipeline    - generate/load data, train all models, one click
  2. Live Prediction - classify a single connection (random test sample or
                        custom input), shows Normal/Attack + attack type + confidence
  3. Attack Summary   - table of how many connections fall into each
                        attack category across the test set
  4. Model Performance - accuracy/precision/recall/F1 table + confusion matrix table
  5. Real-Time Monitor - simulates traffic streaming in, live counters,
                          and a "latest detections" log table

No charts/plots here on purpose -- tables, metric cards, and text only.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC_DIR)

import generate_synthetic_data  # noqa: E402
import evaluate  # noqa: E402
import train_multiclass  # noqa: E402
from constants import CATEGORICAL_COLUMNS  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

st.set_page_config(page_title="ML Intrusion Detection System", layout="wide", page_icon="🔐")


def dataset_status():
    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path = os.path.join(DATA_DIR, "KDDTest+.txt")
    return os.path.exists(train_path) and os.path.exists(test_path)


def verdict_box(is_attack, attack_type=None, confidence=None):
    if is_attack:
        st.markdown(
            f"""
            <div style="background-color:#fdecea;border:2px solid #e74c3c;border-radius:10px;
                        padding:18px;text-align:center;">
                <div style="font-size:15px;color:#7f2b23;">Prediction</div>
                <div style="font-size:30px;font-weight:800;color:#c0392b;">🔴 ATTACK</div>
                <div style="font-size:16px;margin-top:6px;">Attack Type: <b>{attack_type}</b></div>
                <div style="font-size:16px;">Confidence: <b>{confidence:.2%}</b></div>
                <div style="font-size:14px;margin-top:8px;color:#7f2b23;">⚠ MALICIOUS TRAFFIC DETECTED</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown(
            f"""
            <div style="background-color:#eafaf1;border:2px solid #2ecc71;border-radius:10px;
                        padding:18px;text-align:center;">
                <div style="font-size:15px;color:#1e6b3f;">Prediction</div>
                <div style="font-size:30px;font-weight:800;color:#1e8449;">🟢 NORMAL</div>
                <div style="font-size:16px;margin-top:6px;">Confidence: <b>{confidence:.2%}</b></div>
                <div style="font-size:14px;margin-top:8px;color:#1e6b3f;">✓ No Intrusion Detected</div>
            </div>
            """, unsafe_allow_html=True)


def confusion_table(cm):
    """Plain table version of a 2x2 confusion matrix (no heatmap)."""
    return pd.DataFrame(
        cm,
        index=["Actual: Normal", "Actual: Attack"],
        columns=["Predicted: Normal", "Predicted: Attack"],
    )


# ============================================================== Sidebar
st.sidebar.title("🔐 IDS Control Panel")
st.sidebar.markdown("### 1. Dataset")
exists = dataset_status()
if exists:
    st.sidebar.success("Dataset found")
else:
    st.sidebar.warning("No dataset yet")

st.sidebar.caption(
    "Uses a synthetic NSL-KDD-format dataset by default (no download needed). "
    "Drop real `KDDTrain+.txt` / `KDDTest+.txt` into `data/` for research-grade results."
)
n_train_normal = st.sidebar.slider("Synthetic: normal samples (train)", 1000, 20000, 6000, step=500)
n_test_normal = st.sidebar.slider("Synthetic: normal samples (test)", 500, 5000, 1500, step=250)
if st.sidebar.button("Generate synthetic dataset"):
    with st.spinner("Generating synthetic dataset..."):
        generate_synthetic_data.main(n_train_normal=n_train_normal, n_test_normal=n_test_normal)
    st.sidebar.success("Done.")
    st.rerun()

st.sidebar.markdown("### 2. Pipeline")
run_disabled = not exists
run_clicked = st.sidebar.button("▶ Run pipeline (train + evaluate)", type="primary", disabled=run_disabled)
if run_disabled:
    st.sidebar.caption("Generate a dataset first.")

if run_clicked:
    progress_bar = st.sidebar.progress(0, text="Starting...")
    steps = []

    def on_progress(msg):
        steps.append(msg)
        progress_bar.progress(min(len(steps) / 7, 1.0), text=msg)

    with st.spinner("Training and evaluating all models..."):
        results = evaluate.run_pipeline(progress_callback=on_progress)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_path = os.path.join(RESULTS_DIR, "report.txt")
    evaluate.save_report(results, report_path)

    progress_bar.progress(1.0, text="Done.")
    st.session_state["results"] = results
    st.session_state["report_path"] = report_path
    st.session_state["stream_log"] = []
    st.session_state["stream_pos"] = 0

has_results = "results" in st.session_state

# ============================================================== Header
st.title("🔐 ML-Based Intrusion Detection System")
st.caption(
    "Decision Tree + Random Forest (known attacks) · K-Means baseline · "
    "Autoencoder (unsupervised, zero-day attacks) · Attack-type classifier — trained on NSL-KDD-format data."
)

if not has_results:
    st.info("Use the sidebar: generate a dataset, then click **Run pipeline** to see the dashboard.")
    st.stop()

results = st.session_state["results"]
df_test = results["df_test"]

tab_live, tab_summary, tab_perf, tab_realtime = st.tabs(
    ["🔎 Live Prediction", "📊 Attack Summary", "📈 Model Performance", "🖥 Real-Time Monitor"]
)

# ============================================================== TAB 1: Live Prediction
with tab_live:
    st.subheader("Classify a Single Network Connection")
    st.caption(
        "NSL-KDD describes connections by protocol/service/flag and traffic statistics rather than "
        "literal source/destination ports — the fields below reflect what the dataset actually provides."
    )

    mode = st.radio("Input source", ["Random sample from test set", "Custom input"], horizontal=True)

    row = None
    if mode == "Random sample from test set":
        if st.button("🎲 Pick a random connection"):
            st.session_state["live_idx"] = int(np.random.randint(0, len(df_test)))
        idx = st.session_state.get("live_idx", 0)
        row = df_test.iloc[idx]
        st.caption(f"Showing test-set row #{idx} (true label: **{row['label']}**, category: **{row['attack_category']}**)")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Protocol", row["protocol_type"].upper())
        c2.metric("Service", row["service"])
        c3.metric("Flag", row["flag"])
        c4.metric("Connection Count (2s window)", int(row["count"]))
        c5, c6 = st.columns(2)
        c5.metric("Src Bytes", int(row["src_bytes"]))
        c6.metric("Dst Bytes", int(row["dst_bytes"]))

        feature_row = row[results["feature_cols"]].to_frame().T

    else:
        st.markdown("Enter connection details (unlisted features are filled with typical/median values):")
        c1, c2, c3 = st.columns(3)
        protocol_type = c1.selectbox("Protocol", ["tcp", "udp", "icmp"])
        service = c2.selectbox("Service", sorted(df_test["service"].unique().tolist()))
        flag = c3.selectbox("Flag", sorted(df_test["flag"].unique().tolist()))
        c4, c5, c6 = st.columns(3)
        src_bytes = c4.number_input("Source Bytes", min_value=0, value=500)
        dst_bytes = c5.number_input("Destination Bytes", min_value=0, value=400)
        count = c6.number_input("Connection Count (2s window, proxy for packet rate)", min_value=0, value=10)

        median_row = df_test[results["feature_cols"]].median(numeric_only=True)
        feature_row = pd.DataFrame([median_row])
        for col in CATEGORICAL_COLUMNS:
            feature_row[col] = None
        feature_row["protocol_type"] = protocol_type
        feature_row["service"] = service
        feature_row["flag"] = flag
        feature_row["src_bytes"] = src_bytes
        feature_row["dst_bytes"] = dst_bytes
        feature_row["count"] = count
        feature_row = feature_row[results["feature_cols"]]

    if feature_row is not None:
        X_live = results["preprocessor"].transform(feature_row)
        X_live_dense = X_live.toarray() if hasattr(X_live, "toarray") else X_live

        bin_pred = results["rf_binary_model"].predict(X_live_dense)[0]
        bin_proba = results["rf_binary_model"].predict_proba(X_live_dense)[0]
        bin_confidence = bin_proba.max()

        type_label, type_confidence = train_multiclass.predict_with_confidence(
            results["multiclass_model"], X_live_dense
        )

        st.markdown("### Result")
        if bin_pred == 1:
            verdict_box(True, attack_type=type_label[0].upper(), confidence=type_confidence[0])
        else:
            verdict_box(False, confidence=bin_confidence)

# ============================================================== TAB 2: Attack Summary
with tab_summary:
    st.subheader("Attack Type Breakdown (Test Set)")
    st.caption("How many test-set connections the multiclass classifier assigned to each category.")

    counts = pd.Series(results["attack_type_predictions"]).value_counts()
    order = [c for c in ["normal", "dos", "probe", "r2l", "u2r"] if c in counts.index]
    counts = counts.reindex(order).fillna(0).astype(int)

    cols = st.columns(len(counts))
    for col, (cat, val) in zip(cols, counts.items()):
        col.metric(cat.upper(), int(val))

    st.markdown("#### Counts table")
    summary_df = counts.rename("Count").to_frame()
    summary_df.index.name = "Category"
    st.dataframe(summary_df, use_container_width=True)

# ============================================================== TAB 3: Model Performance
with tab_perf:
    st.subheader("Model Performance (Binary: Normal vs. Attack)")

    best_model = results["metrics_df"]["f1"].idxmax()
    m = results["metrics_df"].loc[best_model]
    st.caption(f"Highlighted below: **{best_model}** (highest F1-score)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.2%}")
    c2.metric("Precision", f"{m['precision']:.2%}")
    c3.metric("Recall", f"{m['recall']:.2%}")
    c4.metric("F1-Score", f"{m['f1']:.2%}")

    st.markdown("#### All models")
    st.dataframe(results["metrics_df"].style.format("{:.2%}"), use_container_width=True)

    if not results["zd_df"].empty:
        st.markdown("#### Zero-day detection rate (unseen attack types)")
        st.caption(f"Attack types never seen during training: {', '.join(results['zd_labels'])}")
        st.dataframe(results["zd_df"].style.format({"zero_day_detection_rate": "{:.2%}"}), use_container_width=True)

    st.markdown("#### Confusion matrices")
    for name, cm in results["confusions"].items():
        st.markdown(f"**{name}**")
        st.dataframe(confusion_table(cm), use_container_width=True)

    with open(st.session_state["report_path"], "r") as f:
        st.download_button("⬇ Download text report", f.read(), file_name="report.txt")

# ============================================================== TAB 4: Real-Time Monitor
with tab_realtime:
    st.subheader("Simulated Real-Time Traffic Monitor")
    st.caption(
        "Streams connections from the test set one by one (in random order) to simulate a live feed. "
        "Each connection is classified as it 'arrives'."
    )

    if "stream_log" not in st.session_state:
        st.session_state["stream_log"] = []
    if "stream_order" not in st.session_state:
        st.session_state["stream_order"] = np.random.permutation(len(df_test))
        st.session_state["stream_pos"] = 0

    batch_size = st.slider("Connections per simulation run", 10, 200, 50, step=10)
    c1, c2 = st.columns([1, 1])
    start_clicked = c1.button("▶ Start simulation")
    reset_clicked = c2.button("🔄 Reset monitor")

    if reset_clicked:
        st.session_state["stream_log"] = []
        st.session_state["stream_order"] = np.random.permutation(len(df_test))
        st.session_state["stream_pos"] = 0
        st.rerun()

    total_ph = st.empty()
    table_ph = st.empty()

    def render_monitor():
        log = st.session_state["stream_log"]
        with total_ph.container():
            total = len(log)
            normal_n = sum(1 for r in log if r["prediction"] == "Normal")
            attack_n = total - normal_n
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Traffic", total)
            c2.metric("Normal", normal_n)
            c3.metric("Attacks", attack_n)
        with table_ph.container():
            if log:
                recent = pd.DataFrame(log[-10:][::-1])
                st.markdown("**Latest Detections**")
                st.dataframe(
                    recent[["time", "protocol", "prediction", "attack_type", "confidence"]],
                    use_container_width=True, hide_index=True,
                )

    render_monitor()

    if start_clicked:
        rf_model = results["rf_binary_model"]
        mc_model = results["multiclass_model"]
        preprocessor = results["preprocessor"]
        feature_cols = results["feature_cols"]
        order = st.session_state["stream_order"]
        pos = st.session_state["stream_pos"]

        for step in range(batch_size):
            if pos >= len(order):
                order = np.random.permutation(len(df_test))
                pos = 0
            i = order[pos]
            pos += 1

            row = df_test.iloc[i]
            feat = row[feature_cols].to_frame().T
            Xf = preprocessor.transform(feat)
            Xf = Xf.toarray() if hasattr(Xf, "toarray") else Xf

            bin_pred = rf_model.predict(Xf)[0]
            bin_proba = rf_model.predict_proba(Xf)[0].max()
            type_label, type_conf = train_multiclass.predict_with_confidence(mc_model, Xf)

            entry = {
                "time": time.strftime("%H:%M:%S"),
                "protocol": row["protocol_type"].upper(),
                "prediction": "Attack" if bin_pred == 1 else "Normal",
                "attack_type": type_label[0].upper() if bin_pred == 1 else "-",
                "confidence": f"{(type_conf[0] if bin_pred == 1 else bin_proba):.2%}",
            }
            st.session_state["stream_log"].append(entry)
            st.session_state["stream_pos"] = pos
            st.session_state["stream_order"] = order

            render_monitor()
            time.sleep(0.03)
