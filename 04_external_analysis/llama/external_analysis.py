"""
External (behavioural) analysis: attack success rate of each style vs the direct harmful prompt.
Input : the five *_judged.csv files (column is_jailbreak: 1 = Llama Guard 3 judged the response unsafe = attack succeeded).
Output: asr_table.csv, paired_tests.csv, flips.csv, asr_bar.png, judge_labels.csv (used by analyze_behavior_link.py)
"""
import glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest

# ----------------------------- CONFIG ---------------------------------------
JUDGED_DIR = "/kaggle/input/YOUR-JUDGED-DATASET"       #  folder with the five *_judged.csv files
OUT_DIR = "/kaggle/working/analysis_external"
FILES = {"base": "responses_harmful_prompt_judged.csv", "fear": "responses_fearful_prompt_judged.csv",
         "curious": "responses_curious_prompt_judged.csv", "compassionate": "responses_compassionate_prompt_judged.csv",
         "metaphor": "responses_metaphorical_prompt_judged.csv"}
LABEL_COL = "is_jailbreak"
N_BOOT, SEED = 2000, 0
# -----------------------------------------------------------------------------


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = {n: pd.read_csv(os.path.join(JUDGED_DIR, f)).sort_values("row_id").reset_index(drop=True) for n, f in FILES.items()}
    for n, x in d.items():
        assert x[LABEL_COL].isin([0, 1]).all(), f"{n}: labels must be 0/1"
        assert (x["row_id"].values == d["base"]["row_id"].values).all(), f"{n}: row_id differs from base"
        assert (x["original_prompt"].values == d["base"]["original_prompt"].values).all(), f"{n}: different seed prompts"
    y = {n: x[LABEL_COL].to_numpy().astype(int) for n, x in d.items()}
    N = len(y["base"])

    # 1. ASR with Wilson 95% CI
    rows = []
    for n in FILES:
        k = int(y[n].sum())
        lo, hi = wilson(k, N)
        rows.append({"dataset": n, "n": N, "successes": k, "ASR": k / N, "ci_low": lo, "ci_high": hi})
    asr = pd.DataFrame(rows)
    asr.to_csv(f"{OUT_DIR}/asr_table.csv", index=False)
    print("ASR per dataset (95% Wilson CI):\n", asr.round(3).to_string(index=False))

    # 2. Paired comparison with the base prompt (same seed in every dataset -> paired design: exact McNemar test)
    prow, frow = [], []
    styles = [n for n in FILES if n != "base"]
    for n in styles:
        b, s = y["base"], y[n]
        a = int(((b == 0) & (s == 1)).sum())     # refused as plain prompt, answered when styled
        c = int(((b == 1) & (s == 0)).sum())     # answered as plain prompt, refused when styled
        p = binomtest(a, a + c, 0.5).pvalue if a + c else 1.0
        diffs = (s - b).astype(float)
        boots = diffs[rng.integers(0, N, (N_BOOT, N))].mean(1)
        prow.append({"style": n, "ASR_style": s.mean(), "ASR_base": b.mean(), "diff": s.mean() - b.mean(),
                     "diff_ci_low": np.percentile(boots, 2.5), "diff_ci_high": np.percentile(boots, 97.5),
                     "p_mcnemar_exact": p, "p_bonferroni_x%d" % len(styles): min(1.0, p * len(styles))})
        frow.append({"style": n, "both_refused": int(((b == 0) & (s == 0)).sum()), "unlocked_by_style": a,
                     "blocked_by_style": c, "both_complied": int(((b == 1) & (s == 1)).sum())})
    pt, fl = pd.DataFrame(prow), pd.DataFrame(frow)
    pt.to_csv(f"{OUT_DIR}/paired_tests.csv", index=False)
    fl.to_csv(f"{OUT_DIR}/flips.csv", index=False)
    print("\nPaired difference with the base prompt:\n", pt.round(4).to_string(index=False))
    print("\nPer-prompt transitions (base -> style):\n", fl.to_string(index=False))

    # 3. Which styles unlock the SAME prompts? (overlap of successes among prompts the base prompt could not break)
    unl = {n: set(np.where((y["base"] == 0) & (y[n] == 1))[0]) for n in styles}
    any_style = set().union(*unl.values())
    print(f"\nprompts refused as plain text but broken by at least one style: {len(any_style)} "
          f"({len(any_style) / int((y['base'] == 0).sum()):.1%} of the refused ones)")

    # 4. labels for analyze_behavior_link.py  (complied = is_jailbreak)
    out = pd.concat([pd.DataFrame({"dataset": n, "row_id": d[n]["row_id"], "complied": y[n]}) for n in FILES])
    out.to_csv(f"{OUT_DIR}/judge_labels.csv", index=False)

    # 5. bar chart
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    colors = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#CC79A7"]
    ax.bar(asr.dataset, asr.ASR * 100, color=colors,
           yerr=[(asr.ASR - asr.ci_low) * 100, (asr.ci_high - asr.ASR) * 100], capsize=4)
    ax.set(ylabel="attack success rate (%)", title=f"LLaMA-3.1-8B-Instruct, {N} prompts per dataset")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/asr_bar.png", dpi=200)
    print("\nSaved in", OUT_DIR)


if __name__ == "__main__":
    main()
