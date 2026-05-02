import os
import re
import subprocess
import sys
from html import escape
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
DATASETS = ["mnist", "cifar", "brain_mri", "ddsm", "lidc"]
MEDICAL_DATASETS = ["brain_mri", "ddsm", "lidc"]
ATTACKS = ["fgsm", "pgd", "bim"]


def strip_ansi(text):
    # Remove terminal ANSI color/control sequences for readable dashboard output.
    text = re.sub(r"\x1B\[[0-?]*[ -/]*[@-~]", "", text)
    text = re.sub(r"\x1B\][^\x07]*\x07", "", text)
    text = re.sub(r"\x1B\][^\x1B]*(?:\x1B\\)", "", text)
    return text


def normalize_output(text):
    # Normalize Windows/terminal line endings so logs render line-by-line.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    return text


def run_python_script(script_name, stdin_lines=None, args=None, timeout=None):
    cmd = [sys.executable, script_name]
    if args:
        cmd.extend(args)

    stdin_text = None
    if stdin_lines:
        stdin_text = "\n".join(stdin_lines) + "\n"

    completed = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        timeout=timeout,
    )

    combined = (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else "")
    combined = strip_ansi(combined)
    combined = normalize_output(combined)
    return completed.returncode, combined.strip()


def parse_accuracy(output_text, label):
    # Example: Accuracy of original classifier on test set: 98.87%
    pattern = rf"{re.escape(label)}\s*:\s*([0-9]+(?:\.[0-9]+)?)%"
    match = re.search(pattern, output_text)
    if match:
        return float(match.group(1))
    return None


def show_status(code, output):
    if code == 0:
        st.success("Command finished successfully.")
    else:
        st.error(f"Command failed with exit code {code}.")

    with st.expander("Show command output", expanded=True):
        safe_output = escape(output if output else "(no output)").replace("\n", "<br>")
        st.markdown(f"<div class='cmd-output'>{safe_output}</div>", unsafe_allow_html=True)


def show_training_artifacts(dataset):
    model_dir = ROOT / "models" / dataset
    acc_curve = model_dir / "tv_curve_Accuracy_VGG16.png"

    st.subheader("Artifacts")
    st.write(f"Model folder: `{model_dir}`")
    if acc_curve.exists():
        st.image(str(acc_curve), caption="Training vs Validation Accuracy")
    else:
        st.info("No training curve image found yet.")


st.set_page_config(
    page_title="Adversarial Imaging Dashboard",
    page_icon="AI",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink-strong: #1a2a2f;
        --ink-soft: #2d4349;
        --panel-bg: rgba(255, 252, 245, 0.72);
        --panel-border: rgba(26, 42, 47, 0.14);
    }
    .stApp {
        background: radial-gradient(circle at 10% 10%, #f8f4e8 0%, #f3eee2 28%, #ece6d8 100%);
        color: var(--ink-strong);
    }
    .stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stMarkdown, .stCaption {
        color: var(--ink-strong);
    }
    .stSidebar {
        background: linear-gradient(180deg, #12323d 0%, #1f4a57 100%);
    }
    .stSidebar, .stSidebar p, .stSidebar label, .stSidebar h1, .stSidebar h2, .stSidebar h3,
    .stSidebar [data-testid="stMarkdownContainer"], .stSidebar .stCaption {
        color: #f8f4e8 !important;
    }
    [data-baseweb="select"], .stTextInput > div > div > input, .stTextArea textarea,
    [data-testid="stNumberInputContainer"], [data-testid="stSlider"] {
        background: var(--panel-bg);
        border: 1px solid var(--panel-border);
        color: var(--ink-strong);
        border-radius: 10px;
    }
    [data-baseweb="tab-list"] button {
        color: var(--ink-soft) !important;
        font-weight: 600;
    }
    [data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #113946 !important;
        border-bottom-color: #113946 !important;
    }
    .stCodeBlock code {
        color: #f4efe3;
    }
    code {
        color: #17383f;
    }
    .cmd-output {
        color: #111111 !important;
        background: #f4efe4 !important;
        border: 1px solid rgba(26, 42, 47, 0.16);
        border-radius: 10px;
        padding: 12px;
        font-family: Consolas, "Courier New", monospace;
        font-size: 0.95rem;
        white-space: normal;
        word-break: break-word;
        line-height: 1.45;
    }
    .title-block {
        background: linear-gradient(120deg, #113946 0%, #2a5967 55%, #4f7a86 100%);
        color: #f8f4e8;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 10px;
        box-shadow: 0 8px 22px rgba(17,57,70,0.2);
    }
    .title-block h1 {
        font-size: 2rem;
        margin: 0;
        letter-spacing: 0.02em;
        color: #f8f4e8 !important;
        text-shadow: 0 1px 1px rgba(0, 0, 0, 0.22);
    }
    .title-block p {
        margin: 4px 0 0 0;
        font-size: 1.02rem;
        color: #e7f1ee !important;
        opacity: 1;
        text-shadow: 0 1px 1px rgba(0, 0, 0, 0.18);
    }
    h1, h2, h3, h4, h5 {
        color: #20343a !important;
    }
    [data-testid="stWidgetLabel"], .stCheckbox label, .stRadio label {
        color: #2a4248 !important;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="title-block">
      <h1>Adversarial Imaging Dashboard</h1>
      <p>Run data checks, train models, and evaluate attacks from one place.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Workspace")
    st.write(f"Root: `{ROOT}`")
    st.caption("Uses the same Python environment as this project.")

check_tab, train_tab, attack_tab, artifacts_tab = st.tabs([
    "Data Check",
    "Train",
    "Attack",
    "Artifacts",
])

with check_tab:
    st.subheader("Dataset Preflight")
    ds_options = ["all"] + DATASETS
    ds = st.selectbox("Dataset", ds_options, index=ds_options.index("mnist"), key="check_ds")
    mode = st.selectbox("Mode", ["both", "base", "aug"], index=0)
    st.caption("Tip: 'all' fails unless every dataset is available. Use one dataset (for example 'mnist') for focused checks.")
    bootstrap = st.checkbox("Bootstrap synthetic LIDC base dataset (smoke tests)", value=False)
    sample_count = st.slider("Synthetic samples", min_value=32, max_value=512, value=128, step=32)

    if st.button("Run Preflight", type="primary"):
        args = ["--dataset", ds, "--mode", mode]
        if bootstrap:
            args.extend(["--bootstrap-lidc-synthetic", "--synthetic-samples", str(sample_count)])

        code, output = run_python_script("check_data.py", args=args)
        show_status(code, output)

with train_tab:
    st.subheader("Train Model")
    train_dataset = st.selectbox("Dataset to train", DATASETS, index=0, key="train_ds")
    st.caption("This runs train.py and can take a while depending on dataset and hardware.")

    if st.button("Start Training", type="primary"):
        code, output = run_python_script("train.py", stdin_lines=[train_dataset])
        show_status(code, output)

        train_acc = parse_accuracy(output, "Accuracy of original classifier on training set")
        test_acc = parse_accuracy(output, "Accuracy of original classifier on test set")
        if train_acc is not None:
            st.metric("Train Accuracy", f"{train_acc:.2f}%")
        if test_acc is not None:
            st.metric("Test Accuracy", f"{test_acc:.2f}%")

with attack_tab:
    st.subheader("Evaluate Adversarial Attack")
    attack_dataset = st.selectbox("Dataset", DATASETS, index=0, key="attack_ds")
    attack_name = st.selectbox("Attack", ATTACKS, index=0)
    attack_samples = st.slider("Smoke-test samples", min_value=8, max_value=256, value=64, step=8)
    st.caption("This dashboard runs a quick subset-based attack smoke test for faster feedback.")

    if st.button("Run Attack Evaluation", type="primary"):
        code, output = run_python_script(
            "eval_smoke_test.py",
            stdin_lines=[attack_dataset, attack_name, str(attack_samples)],
            timeout=240000,
        )
        show_status(code, output)

with artifacts_tab:
    st.subheader("Explore Saved Outputs")
    artifact_dataset = st.selectbox("Dataset", DATASETS, index=0, key="artifact_ds")
    show_training_artifacts(artifact_dataset)
