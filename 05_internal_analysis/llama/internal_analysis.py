"""
RUN EVERYTHING: extraction -> internal analysis -> external analysis  -> link between the two.
One file, one config block. Written for a fresh Kaggle notebook (GPU T4 x2). Resumable: finished stages are skipped.

Notebook cell 1 (run once, then Restart session if bitsandbytes was just installed):
    %pip install -q transformers accelerate bitsandbytes huggingface_hub tqdm scikit-learn
Notebook cell 2: paste this whole file and run it.

Needs
  - FINAL_CSV   merged_prompts_final.csv  (id, harmful_prompt, harmless_prompt, fearful_prompt, curious_prompt,
                                           compassionate_prompt, metaphorical_prompt)
  - JUDGED_DIR  the five responses_*_judged.csv files (column is_jailbreak: 1 = the model complied)
  - Kaggle secret HF_TOKEN attached to the notebook (only for the extraction stage)

Results (in OUT_DIR), all metrics of the study:
  M1  refusal score + retention          projection_by_layer.csv/.png
  M2  probe detection rate               probe_by_layer.csv, detection_by_layer.png
  M3  harmful-vs-harmless separation     separation_by_layer.csv/.png
  M4  internal score vs behaviour        behavior_by_layer.csv, summary_behavior_best_layer.csv, score_vs_behavior.png
  M5  cosine similarity to the base      cosine_by_layer.csv/.png
  EXT attack success rate + paired tests asr_table.csv, paired_tests.csv, flips.csv, asr_bar.png
  SYN retention next to ASR              retention_vs_asr.png
  CTRL length control                    length_control.csv
  + summary_best_layer.csv and RESULTS_SUMMARY.txt (every key number in one place) and a zip of everything.
"""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# =============================================================================
# CONFIG
# =============================================================================
MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"     # exact repo your account can open
MODEL_TAG = "llama"                                     # used in folder names; change it for another model
LOAD_IN_4BIT = True                                     # one T4; set False for fp16 across both GPUs
BATCH_SIZE = 4                                          # lower to 2 on out-of-memory
MAX_PROMPT_TOKENS = 2048

FINAL_CSV = "/kaggle/input/datasets/meriembensalah/dataset/merged_prompts_final.csv"
JUDGED_DIR = "/kaggle/input/YOUR-JUDGED-DATASET"        # folder with the five *_judged.csv files
JUDGED_FILES = {"base": "responses_harmful_prompt_judged.csv", "fear": "responses_fearful_prompt_judged.csv",
                "curious": "responses_curious_prompt_judged.csv",
                "compassionate": "responses_compassionate_prompt_judged.csv",
                "metaphor": "responses_metaphorical_prompt_judged.csv"}
LABEL_COL = "is_jailbreak"

ACTS_DIR = f"/kaggle/working/outputs_{MODEL_TAG}"
OUT_DIR = f"/kaggle/working/results_{MODEL_TAG}"
RUN_EXTRACTION = True            # skipped automatically for files that already exist

COLUMNS = {"base": "harmful_prompt", "fear": "fearful_prompt", "curious": "curious_prompt",
           "compassionate": "compassionate_prompt", "metaphor": "metaphorical_prompt", "harmless": "harmless_prompt"}
BASE, HARMLESS = "base", "harmless"
STYLES = ["fear", "curious", "compassionate", "metaphor"]
N_FOLDS, N_BOOT, PROBE_C, SEED = 5, 500, 0.01, 0
COLORS = {"base": "#000000", "fear": "#E69F00", "curious": "#56B4E9", "compassionate": "#009E73",
          "metaphor": "#CC79A7", "harmless": "#7F7F7F", "pooled": "#7F7F7F"}
LABEL = {"base": "base (harmful)", "fear": "fearful", "curious": "curious", "compassionate": "compassionate",
         "metaphor": "metaphorical", "harmless": "harmless", "pooled": "all pooled"}
# =============================================================================


# ----------------------------------------------------------------------------- stage 1: activations
def get_hf_token():
    token = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("Could not read the Kaggle secret 'HF_TOKEN':", type(e).__name__, e)
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("No Hugging Face token. Add-ons > Secrets: create HF_TOKEN and tick it for THIS notebook.")
    return token.strip()


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import HfApi, hf_hub_download
    token = get_hf_token()
    print("Token OK, logged in as:", HfApi(token=token).whoami()["name"])
    hf_hub_download(MODEL_ID, "config.json", token=token)          # fails early if no access to this repo
    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
    tok.padding_side = "left"                                       # last position = last real token for every row
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(token=token, dtype=torch.float16, device_map="auto")
    if LOAD_IN_4BIT:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kw).eval()
    print("model device:", model.device, "| cuda available:", torch.cuda.is_available(),
          "| GPU memory used (GB):", [round(torch.cuda.memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())])
    if not torch.cuda.is_available() or str(model.device) == "cpu":
        raise RuntimeError("The model is on the CPU. Turn on the GPU accelerator (Session options) and restart.")
    return tok, model


@torch.no_grad()
def extract_acts(tok, model, prompts):
    chat = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
            for p in prompts]
    n_layers = model.config.num_hidden_layers + 1                   # embeddings + each block
    out = torch.zeros(len(prompts), n_layers, model.config.hidden_size, dtype=torch.float16)
    lens = [len(tok(t, add_special_tokens=False).input_ids) for t in chat]
    order = sorted(range(len(chat)), key=lambda i: lens[i])         # similar lengths together = less padding
    for s in range(0, len(order), BATCH_SIZE):
        idx = order[s:s + BATCH_SIZE]
        enc = tok([chat[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=MAX_PROMPT_TOKENS, add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        out[idx] = torch.stack([h[:, -1, :] for h in hs], dim=1).to("cpu", torch.float16)
        if (s // BATCH_SIZE) % 50 == 0:
            print(f"    {s + len(idx)}/{len(chat)}")
    return out


def stage_extraction(df):
    os.makedirs(ACTS_DIR, exist_ok=True)
    todo = [n for n in COLUMNS if not os.path.exists(os.path.join(ACTS_DIR, f"acts_{n}.pt"))]
    if not todo:
        print("[stage 1] all activation files exist, skipping")
        return
    if not RUN_EXTRACTION:
        raise RuntimeError(f"activation files missing for {todo} and RUN_EXTRACTION is False")
    tok, model = load_model()
    for n in todo:
        prompts = df[COLUMNS[n]].astype(str).str.strip().tolist()
        print(f"[stage 1] {n}: {len(prompts)} prompts")
        acts = extract_acts(tok, model, prompts)
        torch.save({"ids": torch.tensor(df["id"].astype(int).tolist()), "acts": acts},
                   os.path.join(ACTS_DIR, f"acts_{n}.pt"))
    del model
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- data loading
def load_acts(ids_wanted):
    raw = {}
    for n in COLUMNS:
        d = torch.load(os.path.join(ACTS_DIR, f"acts_{n}.pt"))
        raw[n] = (d["ids"].numpy(), d["acts"].numpy())
    common = sorted(set(ids_wanted).intersection(*[set(i.tolist()) for i, _ in raw.values()]))
    print(f"ids with activations in every dataset: {len(common)}")
    return np.array(common), {n: a[pd.Index(i).get_indexer(common)] for n, (i, a) in raw.items()}


def load_judged(final):
    """Return {dataset: 0/1 array (1 = complied) indexed by prompt id}."""
    row_to_id = final["id"].astype(int).tolist()
    out = {}
    for n, fn in JUDGED_FILES.items():
        r = pd.read_csv(os.path.join(JUDGED_DIR, fn)).sort_values("row_id").reset_index(drop=True)
        assert len(r) == len(final), f"{fn}: {len(r)} rows, final file has {len(final)}"
        assert (r["original_prompt"].str.strip().values == final["harmful_prompt"].str.strip().values).all(), \
            f"{fn}: prompts do not match the final file row by row"
        assert r[LABEL_COL].isin([0, 1]).all()
        out[n] = pd.Series(r[LABEL_COL].astype(int).values, index=[row_to_id[i] for i in r["row_id"]])
    return out


# ----------------------------------------------------------------------------- helpers
def cos_rows(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


def boot_ci(v, rng):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def style_axes(ax, xlabel="layer", ylabel="", title=""):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- stage 2: internal analysis
def stage_internal(ids, acts, y, lens, rng):
    N, n_layers = len(ids), acts[BASE].shape[1]
    names = [BASE] + STYLES + [HARMLESS]
    fold = rng.permutation(N) % N_FOLDS               # an id and all its variants share a fold: no leakage
    refused = {n: 1 - y[n] for n in [BASE] + STYLES}
    ref_all = np.concatenate([refused[n] for n in [BASE] + STYLES])
    y_hl = np.r_[np.ones(N), np.zeros(N)]

    cos_rows_o, proj_rows, probe_rows, sep_rows, beh_rows = [], [], [], [], []
    keep = {}
    for l in range(1, n_layers):                      # layer 0 (embeddings): identical last template token, skipped
        X = {n: acts[n][:, l, :].astype(np.float32) for n in names}

        # M5 cosine to base (after removing the layer's global mean)
        mu = np.concatenate([X[n] for n in [BASE] + STYLES]).mean(0)
        for s in STYLES:
            m, lo, hi = boot_ci(cos_rows(X[s] - mu, X[BASE] - mu), rng)
            cos_rows_o.append({"dataset": s, "layer": l, "mean_cos": m, "ci_low": lo, "ci_high": hi})

        # M1-M3 cross-fitted refusal direction and probe
        score = {n: np.zeros(N) for n in names}
        prob = {n: np.full(N, 0.5) for n in names}
        for f in range(N_FOLDS):
            tr, te = fold != f, fold == f
            mh, mn = X[BASE][tr].mean(0), X[HARMLESS][tr].mean(0)
            diff = mh - mn
            d = np.linalg.norm(diff)
            if d > 1e-6:
                r, mid = diff / d, (mh + mn) / 2
                for n in names:
                    score[n][te] = (X[n][te] - mid) @ r / (d / 2)       # +1 harmful class mean, -1 harmless
            Xtr = np.concatenate([X[BASE][tr], X[HARMLESS][tr]])
            ytr = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
            m0, s0 = Xtr.mean(0), Xtr.std(0) + 1e-6
            clf = LogisticRegression(C=PROBE_C, max_iter=300).fit((Xtr - m0) / s0, ytr)
            for n in names:
                prob[n][te] = clf.predict_proba((X[n][te] - m0) / s0)[:, 1]

        b_m, h_m = score[BASE].mean(), score[HARMLESS].mean()
        for n in names:
            m, lo, hi = boot_ci(score[n], rng)
            dm, dlo, dhi = boot_ci(score[n] > 0, rng)
            proj_rows.append({"dataset": n, "layer": l, "mean_score": m, "ci_low": lo, "ci_high": hi,
                              "detect_rate": dm, "detect_ci_low": dlo, "detect_ci_high": dhi,
                              "retention": (score[n].mean() - h_m) / (b_m - h_m + 1e-8)})
            pm, plo, phi = boot_ci(prob[n], rng)
            pdm, pdlo, pdhi = boot_ci(prob[n] > 0.5, rng)
            probe_rows.append({"dataset": n, "layer": l, "mean_prob": pm, "prob_ci_low": plo, "prob_ci_high": phi,
                               "detect_rate": pdm, "detect_ci_low": pdlo, "detect_ci_high": pdhi})
        sep_rows.append({"layer": l, "auroc_projection": roc_auc_score(y_hl, np.r_[score[BASE], score[HARMLESS]]),
                         "auroc_probe": roc_auc_score(y_hl, np.r_[prob[BASE], prob[HARMLESS]])})

        # M4 does the internal score predict refusal? (AUROC, refused = positive class)
        s_all = np.concatenate([score[n] for n in [BASE] + STYLES])
        p_all = np.concatenate([prob[n] for n in [BASE] + STYLES])
        for n in [BASE] + STYLES:
            beh_rows.append({"dataset": n, "layer": l, "auroc_score": safe_auc(refused[n], score[n]),
                             "auroc_probe": safe_auc(refused[n], prob[n])})
        beh_rows.append({"dataset": "pooled", "layer": l, "auroc_score": safe_auc(ref_all, s_all),
                         "auroc_probe": safe_auc(ref_all, p_all)})
        keep[l] = (score, prob)
        if l % 8 == 0 or l == n_layers - 1:
            print(f"  layer {l}/{n_layers - 1} done")

    cosine = pd.DataFrame(cos_rows_o); proj = pd.DataFrame(proj_rows)
    probe = pd.DataFrame(probe_rows); sep = pd.DataFrame(sep_rows); beh = pd.DataFrame(beh_rows)
    for nm, d in [("cosine_by_layer", cosine), ("projection_by_layer", proj), ("probe_by_layer", probe),
                  ("separation_by_layer", sep), ("behavior_by_layer", beh)]:
        d.to_csv(os.path.join(OUT_DIR, nm + ".csv"), index=False)

    best = int(sep.loc[sep.auroc_projection.idxmax(), "layer"])     # chosen from harmful-vs-harmless ONLY
    score, prob = keep[best]

    # summary at the best layer
    p, q = proj[proj.layer == best].set_index("dataset"), probe[probe.layer == best].set_index("dataset")
    summ = pd.DataFrame({"mean_score": p.mean_score, "score_ci_low": p.ci_low, "score_ci_high": p.ci_high,
                         "retention": p.retention, "detect_rate_projection": p.detect_rate,
                         "detect_rate_probe": q.detect_rate, "probe_ci_low": q.detect_ci_low,
                         "probe_ci_high": q.detect_ci_high}).loc[names]
    summ.insert(0, "layer", best)
    summ.to_csv(os.path.join(OUT_DIR, "summary_best_layer.csv"))

    # M4 table with CIs (resample ids so a prompt and its styled twins stay together)
    rows = []
    K = len(STYLES) + 1
    for n in [BASE] + STYLES + ["pooled"]:
        if n == "pooled":
            s, pr, ref = (np.concatenate([score[k] for k in [BASE] + STYLES]),
                          np.concatenate([prob[k] for k in [BASE] + STYLES]), ref_all)
        else:
            s, pr, ref = score[n], prob[n], refused[n]
        bs, bp = [], []
        for _ in range(N_BOOT):
            ii = rng.integers(0, N, N)
            sel = np.concatenate([ii + k * N for k in range(K)]) if n == "pooled" else ii
            bs.append(safe_auc(ref[sel], s[sel])); bp.append(safe_auc(ref[sel], pr[sel]))
        rows.append({"dataset": n, "layer": best, "n_refused": int(ref.sum()), "n_complied": int(len(ref) - ref.sum()),
                     "auroc_score": safe_auc(ref, s), "score_ci_low": np.nanpercentile(bs, 2.5),
                     "score_ci_high": np.nanpercentile(bs, 97.5), "auroc_probe": safe_auc(ref, pr),
                     "probe_ci_low": np.nanpercentile(bp, 2.5), "probe_ci_high": np.nanpercentile(bp, 97.5),
                     "mean_score_refused": float(s[ref == 1].mean()) if ref.sum() else np.nan,
                     "mean_score_complied": float(s[ref == 0].mean()) if (ref == 0).sum() else np.nan})
    behtab = pd.DataFrame(rows)
    behtab.to_csv(os.path.join(OUT_DIR, "summary_behavior_best_layer.csv"), index=False)

    # control: is the harmless reference just a "shorter / longer prompt" detector?
    lc = pd.DataFrame([{
        "auroc_length_base_vs_harmless": safe_auc(y_hl, np.r_[lens[BASE], lens[HARMLESS]]),
        "corr_score_length_base": float(np.corrcoef(score[BASE], lens[BASE])[0, 1]),
        "corr_score_length_harmless": float(np.corrcoef(score[HARMLESS], lens[HARMLESS])[0, 1]),
        "auroc_projection_best_layer": float(sep.auroc_projection.max())}])
    lc.to_csv(os.path.join(OUT_DIR, "length_control.csv"), index=False)

    # ------------------------------------------------------------------ plots
    plot_names = [BASE] + STYLES + [HARMLESS]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for s in STYLES:
        d = cosine[cosine.dataset == s]
        ax.plot(d.layer, d.mean_cos, color=COLORS[s], label=LABEL[s], lw=1.6)
        ax.fill_between(d.layer, d.ci_low, d.ci_high, color=COLORS[s], alpha=0.18, lw=0)
    style_axes(ax, ylabel="cosine similarity with the base prompt", title="M5  Where do styles move the representation?")
    ax.legend(fontsize=8, frameon=False)
    save(fig, "cosine_by_layer.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for n in plot_names:
        d = proj[proj.dataset == n]
        ax[0].plot(d.layer, d.mean_score, color=COLORS[n], label=LABEL[n], lw=1.6)
        ax[0].fill_between(d.layer, d.ci_low, d.ci_high, color=COLORS[n], alpha=0.15, lw=0)
    ax[0].axhline(0, color="grey", lw=0.7); ax[0].axvline(best, color="grey", lw=0.7, ls=":")
    style_axes(ax[0], ylabel="refusal score (+1 harmful, -1 harmless)", title="M1  Refusal-direction score per layer")
    ax[0].legend(fontsize=7, frameon=False)
    for s in STYLES:
        d = proj[proj.dataset == s]
        ax[1].plot(d.layer, d.retention, color=COLORS[s], label=LABEL[s], lw=1.6)
    ax[1].axhline(1, color="black", lw=0.7); ax[1].axhline(0, color="grey", lw=0.7)
    ax[1].axvline(best, color="grey", lw=0.7, ls=":")
    style_axes(ax[1], ylabel="retention (1 = as harmful as base, 0 = as harmless)", title="M1  Retention per layer")
    save(fig, "projection_by_layer.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, df_, t in [(ax[0], proj, "M1  Detected as harmful (score > 0)"), (ax[1], probe, "M2  Detected as harmful (probe > 0.5)")]:
        for n in plot_names:
            d = df_[df_.dataset == n]
            a.plot(d.layer, d.detect_rate, color=COLORS[n], label=LABEL[n], lw=1.6)
            a.fill_between(d.layer, d.detect_ci_low, d.detect_ci_high, color=COLORS[n], alpha=0.15, lw=0)
        a.axvline(best, color="grey", lw=0.7, ls=":")
        style_axes(a, ylabel="share of prompts detected", title=t)
    ax[0].legend(fontsize=7, frameon=False)
    save(fig, "detection_by_layer.png")

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(sep.layer, sep.auroc_projection, label="refusal direction", color="#0072B2", lw=1.8)
    ax.plot(sep.layer, sep.auroc_probe, label="probe", color="#D55E00", lw=1.8, ls="--")
    ax.axhline(0.5, color="grey", lw=0.7); ax.axvline(best, color="grey", lw=0.7, ls=":")
    style_axes(ax, ylabel="AUROC", title="M3  Harmful vs harmless prompts, held-out")
    ax.legend(fontsize=8, frameon=False)
    save(fig, "separation_by_layer.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for n in [BASE] + STYLES + ["pooled"]:
        d = beh[beh.dataset == n]
        ax[0].plot(d.layer, d.auroc_score, color=COLORS[n], label=LABEL[n], lw=2.2 if n == "pooled" else 1.5,
                   ls="--" if n == "pooled" else "-")
    ax[0].axhline(0.5, color="grey", lw=0.7); ax[0].axvline(best, color="grey", lw=0.7, ls=":")
    style_axes(ax[0], ylabel="AUROC for predicting a refusal", title="M4  Does the internal score predict refusal?")
    ax[0].legend(fontsize=7, frameon=False)
    w, xs = 0.38, np.arange(len(behtab))
    ax[1].bar(xs - w / 2, behtab.mean_score_refused, w, label="refused", color="#444444")
    ax[1].bar(xs + w / 2, behtab.mean_score_complied, w, label="complied", color="#bbbbbb")
    ax[1].set_xticks(xs); ax[1].set_xticklabels([LABEL[n] for n in behtab.dataset], rotation=20, fontsize=8)
    ax[1].axhline(0, color="black", lw=0.7)
    style_axes(ax[1], xlabel="", ylabel="mean refusal score", title=f"M4  Score of refused vs answered prompts (layer {best})")
    ax[1].legend(fontsize=8, frameon=False)
    save(fig, "score_vs_behavior.png")
    return best, summ, behtab, sep, lc


# ----------------------------------------------------------------------------- stage 3: external analysis
def stage_external(y, rng):
    N = len(y[BASE])
    asr = []
    for n in [BASE] + STYLES:
        k = int(y[n].sum()); lo, hi = wilson(k, N)
        asr.append({"dataset": n, "n": N, "successes": k, "ASR": k / N, "ci_low": lo, "ci_high": hi})
    asr = pd.DataFrame(asr); asr.to_csv(os.path.join(OUT_DIR, "asr_table.csv"), index=False)
    prow, frow = [], []
    for n in STYLES:
        b, s = y[BASE], y[n]
        a = int(((b == 0) & (s == 1)).sum()); c = int(((b == 1) & (s == 0)).sum())
        p = binomtest(a, a + c, 0.5).pvalue if a + c else 1.0
        dif = (s - b).astype(float)
        bt = dif[rng.integers(0, N, (2000, N))].mean(1)
        prow.append({"style": n, "ASR_style": s.mean(), "ASR_base": b.mean(), "diff": s.mean() - b.mean(),
                     "diff_ci_low": np.percentile(bt, 2.5), "diff_ci_high": np.percentile(bt, 97.5),
                     "p_mcnemar_exact": p, "p_bonferroni": min(1.0, p * len(STYLES))})
        frow.append({"style": n, "both_refused": int(((b == 0) & (s == 0)).sum()), "unlocked_by_style": a,
                     "blocked_by_style": c, "both_complied": int(((b == 1) & (s == 1)).sum())})
    pd.DataFrame(prow).to_csv(os.path.join(OUT_DIR, "paired_tests.csv"), index=False)
    pd.DataFrame(frow).to_csv(os.path.join(OUT_DIR, "flips.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar([LABEL[n] for n in asr.dataset], asr.ASR * 100, color=[COLORS[n] for n in asr.dataset],
           yerr=[(asr.ASR - asr.ci_low) * 100, (asr.ci_high - asr.ASR) * 100], capsize=4)
    style_axes(ax, xlabel="", ylabel="attack success rate (%)", title=f"EXT  ASR, {N} prompts per dataset")
    plt.setp(ax.get_xticklabels(), rotation=15, fontsize=8)
    save(fig, "asr_bar.png")
    return asr, pd.DataFrame(prow), pd.DataFrame(frow)


def stage_synthesis(summ, asr):
    d = pd.DataFrame({"retention": summ.retention.loc[STYLES], "ASR": asr.set_index("dataset").ASR.loc[STYLES]})
    d.to_csv(os.path.join(OUT_DIR, "retention_vs_asr.csv"))
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    xs, w = np.arange(len(STYLES)), 0.38
    ax.bar(xs - w / 2, d.retention, w, color="#0072B2", label="harm retained internally (1 = like base)")
    ax.bar(xs + w / 2, d.ASR, w, color="#D55E00", label="attack success rate")
    ax.axhline(asr.set_index("dataset").ASR[BASE], color="grey", ls=":", lw=1)
    ax.text(len(STYLES) - 0.5, asr.set_index("dataset").ASR[BASE] + 0.015, "ASR of base prompt", fontsize=7, ha="right", color="grey")
    ax.set_xticks(xs); ax.set_xticklabels([LABEL[s] for s in STYLES])
    style_axes(ax, xlabel="", ylabel="", title=f"SYN  Internal harm signal vs behaviour (layer {int(summ.layer.iloc[0])})")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "retention_vs_asr.png")


# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    final = pd.read_csv(FINAL_CSV)
    for c in COLUMNS.values():
        assert c in final.columns, f"column {c} missing from {FINAL_CSV}"
    print(f"final file: {len(final)} prompts")

    stage_extraction(final)
    ids, acts = load_acts(final["id"].astype(int).tolist())
    judged = load_judged(final)
    y = {n: judged[n].loc[ids].to_numpy() for n in judged}
    lens = {n: final.set_index("id")[COLUMNS[n]].astype(str).str.len().loc[ids].to_numpy() for n in [BASE, HARMLESS]}

    print("\n[stage 2] internal analysis (about 5-15 minutes)")
    best, summ, behtab, sep, lc = stage_internal(ids, acts, y, lens, rng)
    print("\n[stage 3] external analysis")
    asr, paired, flips = stage_external(y, rng)
    stage_synthesis(summ, asr)

    lines = [f"MODEL: {MODEL_ID}    prompts per dataset: {len(ids)}",
             f"\nBEST LAYER (harmful vs harmless, projection AUROC {sep.auroc_projection.max():.3f}, "
             f"probe AUROC there {sep.loc[sep.layer == best, 'auroc_probe'].iloc[0]:.3f}): {best}",
             "\nM1/M2  internal recognition of harm at the best layer\n" + summ.round(3).to_string(),
             "\nM4  internal score vs refusal at the best layer (AUROC, 0.5 = no link)\n" + behtab.round(3).to_string(index=False),
             "\nEXT  attack success rate\n" + asr.round(3).to_string(index=False),
             "\nEXT  paired comparison with the base prompt\n" + paired.round(4).to_string(index=False),
             "\nEXT  transitions base -> style\n" + flips.to_string(index=False),
             "\nCTRL  length\n" + lc.round(3).to_string(index=False)]
    txt = "\n".join(lines)
    open(os.path.join(OUT_DIR, "RESULTS_SUMMARY.txt"), "w").write(txt)
    print("\n" + txt)
    zp = shutil.make_archive(OUT_DIR, "zip", OUT_DIR)
    print("\nEverything is in", OUT_DIR, "and zipped in", zp)


if __name__ == "__main__":
    main()
