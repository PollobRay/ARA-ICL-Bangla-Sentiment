#!/usr/bin/env python3
"""All analyses reported in the paper (Tables 3-7, Supplementary S1), computed from the saved
artefacts in outputs/ (predictions, retrieval lists, prompts, embeddings). No LLM is run.
The only models fitted are the CPU supervised baselines of Section 4.7.

Run from the repository root:  python analysis/run_analysis.py      Outputs -> outputs/analysis/
"""
import json, os, pickle, re, time, unicodedata, warnings
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "outputs")
DATA = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(SRC, "analysis")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)
B = 2000  # bootstrap resamples
SUMMARY = {}

MODELS = [("qwen", "Qwen2.5-7B"), ("gemma", "Gemma-2-2B"), ("llama", "Llama-3.2-3B")]
STRATS = [("zero", "Zero-shot"), ("random", "Random"), ("bm25", "BM25"), ("minilm", "MiniLM"),
          ("banglabert", "BanglaBERT"), ("hybrid", "Hybrid"), ("ara_icl", "ARA-ICL")]
LAB = {"negative": 0, "positive": 1}

# ----------------------------------------------------------------------------- load
train = pd.read_csv(os.path.join(DATA, "train_clean.csv"), encoding="utf-8-sig")
test = pd.read_csv(os.path.join(DATA, "test_clean.csv"), encoding="utf-8-sig")
ytr = train.label.map(LAB).values
yte = test.label.map(LAB).values
N = len(test)

def load_pred(mk, sk):
    for name in (f"{mk}_{sk}.csv",):
        p = os.path.join(ROOT, os.environ.get("ARA_ICL_PREDICTIONS", "outputs/predictions"), name)
        if os.path.exists(p):
            d = pd.read_csv(p, encoding="utf-8-sig").sort_values("test_id").reset_index(drop=True)
            assert (d.test_id.values == np.arange(N)).all()
            assert (d.ground_truth.map(LAB).values == yte).all()
            return d
    raise FileNotFoundError(mk + sk)

PRED, ENC, CORR, TIME = {}, {}, {}, {}
for mk, mn in MODELS:
    for sk, sn in STRATS:
        d = load_pred(mk, sk)
        PRED[(mn, sn)] = d
        ENC[(mn, sn)] = d.prediction.map({"negative": 0, "positive": 1}).fillna(2).astype(int).values
        CORR[(mn, sn)] = (ENC[(mn, sn)] == yte)
        TIME[(mn, sn)] = d.inference_time.values

L = lambda f: pickle.load(open(os.path.join(SRC, f), "rb"))
RET = {"BM25": L("retrieval/bm25_top20.pkl"), "MiniLM": L("retrieval/minilm_top20.pkl"),
       "BanglaBERT": L("retrieval/banglabert_top20.pkl"),
       "Hybrid": L("retrieval/hybrid_top20.pkl")}
ADA = L("retrieval/adaptive_examples.pkl")
APROMPT = L("prompts/ara_icl_prompts.pkl")
conf = np.array([ADA[q]["confidence"] for q in range(N)])
kq = np.array([ADA[q]["chosen_k"] for q in range(N)])

# ----------------------------------------------------------------------------- metrics
def metrics(y, p):
    """p in {0,1,2}; 2 = unparseable output (counted as an error for every metric)."""
    out = {"Accuracy": float(np.mean(y == p))}
    P, R, F = [], [], []
    for c in (0, 1):
        tp = np.sum((y == c) & (p == c)); pp = np.sum(p == c); tt = np.sum(y == c)
        pr = tp / pp if pp else 0.0; rc = tp / tt if tt else 0.0
        f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        P.append(pr); R.append(rc); F.append(f)
    sup = np.array([np.sum(y == 0), np.sum(y == 1)])
    out.update({"Macro P": np.mean(P), "Macro R": np.mean(R), "Macro F1": np.mean(F),
                "Weighted F1": float(np.dot(F, sup) / sup.sum()),
                "Neg P": P[0], "Neg R": R[0], "Neg F1": F[0], "Pos P": P[1], "Pos R": R[1], "Pos F1": F[1],
                "Invalid": int(np.sum(p == 2)), "Correct": int(np.sum(y == p)), "N": int(len(y))})
    return out

def boot_stats(y, p, idx):
    """vectorised accuracy and macro-F1 over bootstrap index matrix idx (B x n)."""
    Y = y[idx]; Pm = p[idx]
    acc = (Y == Pm).mean(1)
    F = []
    for c in (0, 1):
        tp = ((Y == c) & (Pm == c)).sum(1); pp = (Pm == c).sum(1); tt = (Y == c).sum(1)
        pr = np.divide(tp, pp, out=np.zeros_like(tp, float), where=pp > 0)
        rc = np.divide(tp, tt, out=np.zeros_like(tp, float), where=tt > 0)
        F.append(np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(pr), where=(pr + rc) > 0))
    return acc, (F[0] + F[1]) / 2

def mcnemar(ca, cb):
    b = int(np.sum(ca & ~cb)); c = int(np.sum(~ca & cb))
    pv = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, pv

def holm(pvals):
    pvals = np.asarray(pvals); m = len(pvals); order = np.argsort(pvals)
    adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * pvals[j]); adj[j] = min(1, run)
    return adj

IDX = RNG.integers(0, N, size=(B, N))

# =============================================================== A. recomputed metrics
rows = []
BOOT = {}
for (mn, sn), p in ENC.items():
    m = metrics(yte, p)
    a, f = boot_stats(yte, p, IDX)
    BOOT[(mn, sn)] = (a, f)
    m.update({"Model": mn, "Strategy": sn,
              "Acc CI low": np.percentile(a, 2.5), "Acc CI high": np.percentile(a, 97.5),
              "F1 CI low": np.percentile(f, 2.5), "F1 CI high": np.percentile(f, 97.5),
              "Mean time (s)": TIME[(mn, sn)].mean(), "Median time (s)": np.median(TIME[(mn, sn)])})
    rows.append(m)
overall = pd.DataFrame(rows)
cols = ["Model", "Strategy", "Accuracy", "Acc CI low", "Acc CI high", "Macro P", "Macro R", "Macro F1",
        "F1 CI low", "F1 CI high", "Weighted F1", "Neg P", "Neg R", "Neg F1", "Pos P", "Pos R", "Pos F1",
        "Invalid", "Correct", "N", "Mean time (s)", "Median time (s)"]
overall[cols].to_csv(os.path.join(OUT, "A_overall_metrics_recomputed.csv"), index=False)

# compare with originally reported (parsed-only) metrics
orig = pd.read_csv(os.path.join(SRC, "legacy/overall_metrics_summary_original.csv"),
                   encoding="utf-8-sig")
orig["Model"] = orig.Model.str.lower().map(dict(MODELS))
orig["Strategy"] = orig.Method.replace({"ARA_ICL": "ara_icl"}).map(dict(STRATS))
cmp = overall.merge(orig, on=["Model", "Strategy"], suffixes=("", " (orig)"))
cmp[["Model", "Strategy", "Invalid", "Accuracy", "Accuracy (orig)", "Macro F1", "Macro F1 (orig)",
     "Weighted Recall"]].to_csv(os.path.join(OUT, "A_orig_vs_recomputed.csv"), index=False)
SUMMARY["max_abs_macroF1_change"] = float((cmp["Macro F1"] - cmp["Macro F1 (orig)"]).abs().max())
SUMMARY["orig_weighted_recall_equals_parsed_only_accuracy"] = bool(np.allclose(
    cmp["Weighted Recall"], cmp["Correct"] / (cmp["N"] - cmp["Invalid"]), atol=6e-5))

# confusion matrices (rows: true neg/pos; cols: pred neg/pos/invalid)
cm_rows = []
for (mn, sn), p in ENC.items():
    for t in (0, 1):
        r = {"Model": mn, "Strategy": sn, "True": ["Negative", "Positive"][t]}
        for c, nm in enumerate(["Pred Negative", "Pred Positive", "Invalid"]):
            r[nm] = int(np.sum((yte == t) & (p == c)))
        cm_rows.append(r)
pd.DataFrame(cm_rows).to_csv(os.path.join(OUT, "A_confusion_matrices.csv"), index=False)

# =============================================================== B. significance
sig = []
for mk, mn in MODELS:
    pairs = list(combinations([s for _, s in STRATS], 2))
    tmp = []
    for s1, s2 in pairs:
        b, c, pv = mcnemar(CORR[(mn, s1)], CORR[(mn, s2)])
        dacc = BOOT[(mn, s1)][0] - BOOT[(mn, s2)][0]
        df1 = BOOT[(mn, s1)][1] - BOOT[(mn, s2)][1]
        m1, m2 = metrics(yte, ENC[(mn, s1)]), metrics(yte, ENC[(mn, s2)])
        tmp.append({"Model": mn, "A": s1, "B": s2, "A only correct": b, "B only correct": c,
                    "Acc A": m1["Accuracy"], "Acc B": m2["Accuracy"],
                    "dAcc": m1["Accuracy"] - m2["Accuracy"],
                    "dAcc CI low": np.percentile(dacc, 2.5), "dAcc CI high": np.percentile(dacc, 97.5),
                    "dF1": m1["Macro F1"] - m2["Macro F1"],
                    "dF1 CI low": np.percentile(df1, 2.5), "dF1 CI high": np.percentile(df1, 97.5),
                    "McNemar p": pv})
    adj = holm([t["McNemar p"] for t in tmp])
    for t, a in zip(tmp, adj):
        t["Holm p (within model, 21 pairs)"] = a
    sig += tmp
sig = pd.DataFrame(sig)
sig.to_csv(os.path.join(OUT, "B_pairwise_significance.csv"), index=False)

# =============================================================== C. near-duplicates
def norm_text(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = s.replace("‌", "").replace("‍", "")
    return re.sub(r"[\W_]+", "", s)

tr_norm = train.text.map(norm_text); te_norm = test.text.map(norm_text)
tr_set = set(tr_norm)
exact = te_norm.isin(tr_set).values

cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)
Xtr_c = cv.fit_transform(train.text.map(lambda s: unicodedata.normalize("NFC", str(s)).replace("‌", "")))
Xte_c = cv.transform(test.text.map(lambda s: unicodedata.normalize("NFC", str(s)).replace("‌", "")))
S_char = (Xte_c @ Xtr_c.T).toarray()
char_max = S_char.max(1); char_arg = S_char.argmax(1)

Etr = np.load(os.path.join(SRC, "embeddings/minilm_train.npy")); Ete = np.load(os.path.join(SRC, "embeddings/minilm_test.npy"))
S_ml = Ete @ Etr.T
ml_max = S_ml.max(1); ml_arg = S_ml.argmax(1)

ND_CHAR, ND_ML = 0.80, 0.95   # primary thresholds
near = exact | (char_max >= ND_CHAR)  # MiniLM cosine saturates on Bangla (median NN cos 0.95) -> reported, not used
SUMMARY["near_dup"] = {
    "exact_after_normalisation": int(exact.sum()),
    "char_ge_0.80": int((char_max >= 0.80).sum()), "char_ge_0.90": int((char_max >= 0.90).sum()),
    "minilm_ge_0.95": int((ml_max >= 0.95).sum()), "minilm_ge_0.98": int((ml_max >= 0.98).sum()),
    "minilm_nn_cos_median": float(np.median(ml_max)), "char_nn_cos_median": float(np.median(char_max)),
    "flag_strict": int(alt_strict.sum()) if False else int((exact | (char_max >= 0.90)).sum()),
    "flag_lenient": int((exact | (char_max >= 0.70)).sum()),
    "primary_flagged": int(near.sum()), "primary_flagged_pct": float(near.mean() * 100),
    "clean_test_size": int((~near).sum()),
    "clean_test_neg": int(((~near) & (yte == 0)).sum()), "clean_test_pos": int(((~near) & (yte == 1)).sum()),
    "label_agreement_with_nearest_train(char)": float(np.mean(ytr[char_arg[near]] == yte[near])),
    "fig2_example_test0_char_max": float(char_max[0]), "fig2_example_test0_minilm_max": float(ml_max[0]),
}
# sensitivity flags at alternative thresholds
alt = {"strict (char>=0.90 | exact)": exact | (char_max >= 0.90),
       "primary (char>=0.80 | exact)": near,
       "lenient (char>=0.70 | exact)": exact | (char_max >= 0.70)}
pairs_out = pd.DataFrame({"test_id": np.arange(N), "test_text": test.text, "test_label": test.label,
                          "char_max": char_max, "char_nn_text": train.text.values[char_arg],
                          "char_nn_label": train.label.values[char_arg], "minilm_max": ml_max,
                          "minilm_nn_text": train.text.values[ml_arg], "exact_norm": exact, "near_dup": near})
pairs_out.sort_values("char_max", ascending=False).to_csv(os.path.join(OUT, "C_near_duplicate_pairs.csv"), index=False)

clean_rows = []
for (mn, sn), p in ENC.items():
    r = {"Model": mn, "Strategy": sn}
    full = metrics(yte, p)
    r["Acc full"] = full["Accuracy"]; r["F1 full"] = full["Macro F1"]
    for nm, flag in alt.items():
        mm = metrics(yte[~flag], p[~flag]); tag = nm.split()[0]
        r[f"Acc clean[{tag}]"] = mm["Accuracy"]; r[f"F1 clean[{tag}]"] = mm["Macro F1"]
        r[f"n clean[{tag}]"] = int((~flag).sum())
    md = metrics(yte[near], p[near]); r["Acc on flagged"] = md["Accuracy"]
    clean_rows.append(r)
clean = pd.DataFrame(clean_rows)
clean.to_csv(os.path.join(OUT, "C_results_on_cleaned_test.csv"), index=False)

# bootstrap CI + significance on the cleaned test split
cidx = np.where(~near)[0]; nC = len(cidx)
IDXc = RNG.integers(0, nC, size=(B, nC))
crow = []
for (mn, sn), p in ENC.items():
    a, f = boot_stats(yte[cidx], p[cidx], IDXc)
    m = metrics(yte[cidx], p[cidx])
    crow.append({"Model": mn, "Strategy": sn, "Accuracy": m["Accuracy"], "Acc CI low": np.percentile(a, 2.5),
                 "Acc CI high": np.percentile(a, 97.5), "Macro F1": m["Macro F1"],
                 "F1 CI low": np.percentile(f, 2.5), "F1 CI high": np.percentile(f, 97.5),
                 "Neg R": m["Neg R"], "Correct": m["Correct"], "N": m["N"]})
pd.DataFrame(crow).to_csv(os.path.join(OUT, "C_clean_metrics_with_CI.csv"), index=False)
csig = []
for mk, mn in MODELS:
    tmp = []
    for s1, s2 in combinations([s for _, s in STRATS], 2):
        b, c, pv = mcnemar(CORR[(mn, s1)][cidx], CORR[(mn, s2)][cidx])
        tmp.append({"Model": mn, "A": s1, "B": s2, "A only": b, "B only": c, "McNemar p": pv})
    for t, a in zip(tmp, holm([t["McNemar p"] for t in tmp])):
        t["Holm p"] = a
    csig += tmp
pd.DataFrame(csig).to_csv(os.path.join(OUT, "C_clean_pairwise_significance.csv"), index=False)

# how often a fixed-k (k=4) prompt contained a near-duplicate demonstration
def exact_pair(q, ids):
    return any(tr_norm.iloc[i] == te_norm.iloc[q] for i in ids)
nd_in_prompt = {}
for rn, R in RET.items():
    has = np.zeros(N, bool)
    for q in range(N):
        ids = [x["train_id"] for x in R[q][:4]]
        has[q] = (S_char[q, ids].max() >= ND_CHAR) or exact_pair(q, ids)
    nd_in_prompt[rn] = float(has.mean() * 100)
SUMMARY["pct_queries_with_near_dup_demo_in_top4"] = nd_in_prompt

# =============================================================== D. calibration of c(q)
H = np.array([[x["score"] for x in RET["Hybrid"][q]] for q in range(N)])
HL = np.array([[ytr[x["train_id"]] for x in RET["Hybrid"][q]] for q in range(N)])
# verify the recovered formulas
c_rec = 0.4 * H[:, 0] + 0.3 * H[:, :5].mean(1) + 0.2 * (H[:, 0] - H[:, 1]) + 0.1 * H.var(1)
SUMMARY["confidence_formula_max_abs_error"] = float(np.abs(c_rec - conf).max())
SUMMARY["k_rule"] = {"k=8 conf range": [float(conf[kq == 8].min()), float(conf[kq == 8].max())],
                     "k=6 conf range": [float(conf[kq == 6].min()), float(conf[kq == 6].max())],
                     "n_k8": int((kq == 8).sum()), "n_k6": int((kq == 6).sum()),
                     "conf_quantiles": {str(q): float(np.quantile(conf, q)) for q in (0, .1, .25, .5, .75, .9, .99, 1)}}
same_top = all([e["train_id"] for e in ADA[q]["examples"][:4]] == [x["train_id"] for x in RET["Hybrid"][q][:4]]
               for q in range(N))
SUMMARY["ARA_demos_are_hybrid_prefix"] = bool(same_top)

def agree(n):
    p = HL[:, :n].mean(1); return np.maximum(p, 1 - p)
signals = {"c(q) [ARA-ICL confidence]": conf, "Top-1 hybrid score s1": H[:, 0],
           "Neighbour label agreement (top-8)": agree(8), "Neighbour label agreement (top-4)": agree(4)}
cal = []
for mk, mn in MODELS:
    for sn in ("ARA-ICL", "Hybrid"):
        y = CORR[(mn, sn)].astype(int)
        for sname, s in signals.items():
            auc = roc_auc_score(y, s)
            aucs = []
            for b in range(500):
                ii = IDX[b]
                if y[ii].min() != y[ii].max():
                    aucs.append(roc_auc_score(y[ii], s[ii]))
            rpb, ppb = stats.pointbiserialr(y, s)
            rho, prho = stats.spearmanr(s, y)
            cal.append({"Model": mn, "Predictions": sn, "Signal": sname, "AUROC": auc,
                        "AUROC CI low": np.percentile(aucs, 2.5), "AUROC CI high": np.percentile(aucs, 97.5),
                        "Point-biserial r": rpb, "p (r)": ppb})
cal = pd.DataFrame(cal)
cal.to_csv(os.path.join(OUT, "D_confidence_vs_correctness.csv"), index=False)

# accuracy by c(q) quintile
qb = pd.qcut(conf, 5, labels=False, duplicates="drop")
qrows = []
for b in sorted(set(qb)):
    m = qb == b
    r = {"Quintile": int(b) + 1, "c(q) range": f"{conf[m].min():.3f}-{conf[m].max():.3f}", "n": int(m.sum()),
         "Neighbour agreement (top-8)": float(agree(8)[m].mean())}
    for mk, mn in MODELS:
        r[f"{mn} ARA acc"] = float(CORR[(mn, 'ARA-ICL')][m].mean())
    qrows.append(r)
pd.DataFrame(qrows).to_csv(os.path.join(OUT, "D_accuracy_by_confidence_quintile.csv"), index=False)
np.save(os.path.join(OUT, "D_conf.npy"), conf)

# =============================================================== E. adaptive-k analysis
krows = []
for mk, mn in MODELS:
    for kk in (6, 8):
        m = kq == kk
        r = {"Model": mn, "k": kk, "n": int(m.sum())}
        for sn in ("Hybrid", "ARA-ICL", "BM25", "Zero-shot"):
            r[f"{sn} acc"] = float(CORR[(mn, sn)][m].mean())
        krows.append(r)
    b, c, pv = mcnemar(CORR[(mn, "ARA-ICL")], CORR[(mn, "Hybrid")])
    SUMMARY.setdefault("ARA_vs_Hybrid_k4", {})[mn] = {"ARA only": b, "Hybrid only": c, "p": pv}
pd.DataFrame(krows).to_csv(os.path.join(OUT, "E_accuracy_by_assigned_k.csv"), index=False)

# =============================================================== F. efficiency decomposition
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
TOK = {"Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct", "Gemma-2-2B": "unsloth/gemma-2-2b-it",
       "Llama-3.2-3B": "unsloth/Llama-3.2-3B-Instruct"}
TOK = {k: Tokenizer.from_file(hf_hub_download(v, "tokenizer.json")) for k, v in TOK.items()}

HEAD = "You are an expert Bangla sentiment classifier.\n\nPredict whether the sentiment is Positive or Negative.\n\n"
def build_prompt(query, demos):
    s = HEAD
    if demos:
        s += "Examples:\n\n"
        for i, (t, l) in enumerate(demos, 1):
            s += f"Example {i}\nSentence: {t}\nLabel: {l.capitalize()}\n\n"
    s += f"Now classify the following sentence.\n\nSentence: {query}\n\nAnswer using only one word:\nPositive or Negative"
    return s
# sanity: our builder reproduces the stored ARA prompt
ok = sum(build_prompt(APROMPT[q]["query"], [(e["text"], e["label"]) for e in ADA[q]["examples"][:kq[q]]]).strip()
         == APROMPT[q]["prompt"].strip() for q in range(50))
SUMMARY["prompt_builder_matches_stored_prompts(of 50)"] = int(ok)

trtext = train.text.values; trlab = train.label.values
PROMPTS = {"Zero-shot": [build_prompt(test.text[q], []) for q in range(N)],
           "ARA-ICL": [APROMPT[q]["prompt"] for q in range(N)]}
for rn in ("BM25", "MiniLM", "BanglaBERT", "Hybrid"):
    PROMPTS[rn] = [build_prompt(test.text[q], [(trtext[x["train_id"]], trlab[x["train_id"]]) for x in RET[rn][q][:4]])
                   for q in range(N)]
rr = np.random.default_rng(42)  # used for the random-retriever reference in the polarity analysis
# exact random demonstrations of the original runs: train.sample(n=4, random_state=42 + test_id)
PROMPTS["Random"] = [build_prompt(test.text[q], list(zip(*[train.sample(n=4, random_state=42 + q)[c] for c in ("text", "label")])))
                     for q in range(N)]
NTOK = {}
for mn, tk in TOK.items():
    for sn, P in PROMPTS.items():
        NTOK[(mn, sn)] = np.array([len(e.ids) for e in tk.encode_batch(P)])
eff = []
for mk, mn in MODELS:
    xs, ys = [], []
    for sn in ("Zero-shot", "BM25", "MiniLM", "BanglaBERT", "Hybrid"):  # fit on fixed strategies only
        xs.append(NTOK[(mn, sn)]); ys.append(TIME[(mn, sn)])
    x = np.concatenate(xs); y = np.concatenate(ys)
    slope, icpt, r, p, se = stats.linregress(x, y)
    for sn in [s for _, s in STRATS]:
        eff.append({"Model": mn, "Strategy": sn, "Mean prompt tokens": NTOK[(mn, sn)].mean(),
                    "Observed mean time (s)": TIME[(mn, sn)].mean(),
                    "Predicted from prompt length (s)": icpt + slope * NTOK[(mn, sn)].mean(),
                    "slope (ms/token)": slope * 1000, "intercept (s)": icpt, "r": r})
eff = pd.DataFrame(eff)
eff.to_csv(os.path.join(OUT, "F_latency_vs_prompt_length.csv"), index=False)

# cost of the adaptive step itself (fusion + confidence + k selection), CPU, from stored retriever lists
def fuse(lists):
    agg = {}
    for lst in lists:
        s = np.array([x["score"] for x in lst]); n = (s - s.min()) / (s.max() - s.min() + 1e-12)
        for x, v in zip(lst, n):
            agg[x["train_id"]] = agg.get(x["train_id"], 0.0) + v / 3
    return sorted(agg.items(), key=lambda t: -t[1])[:20]
def adaptive_step(top):
    s = np.array([v for _, v in top]); c = 0.4 * s[0] + 0.3 * s[:5].mean() + 0.2 * (s[0] - s[1]) + 0.1 * s.var()
    return 6 if c > 0.55 else 8
t0 = time.perf_counter()
for q in range(N):
    top = fuse([RET["BM25"][q], RET["MiniLM"][q], RET["BanglaBERT"][q]])
t_fuse = (time.perf_counter() - t0) / N
tops = [fuse([RET["BM25"][q], RET["MiniLM"][q], RET["BanglaBERT"][q]]) for q in range(N)]
t0 = time.perf_counter()
ks = [adaptive_step(tops[q]) for q in range(N)]
t_conf = (time.perf_counter() - t0) / N
SUMMARY["adaptive_k_reproduced"] = bool((np.array(ks) == kq).all())
# retrieval cost (excluding neural query encoding, which is shared by Hybrid and ARA-ICL)
from rank_bm25 import BM25Okapi
bm = BM25Okapi([str(t).split() for t in train.text])
t0 = time.perf_counter()
for q in range(200):
    sc = bm.get_scores(str(test.text[q]).split()); np.argpartition(-sc, 20)[:20]
t_bm25 = (time.perf_counter() - t0) / 200
Ebb = np.load(os.path.join(SRC, "embeddings/banglabert_train.npy")); Eq = np.load(os.path.join(SRC, "embeddings/banglabert_test.npy"))
t0 = time.perf_counter()
for q in range(N):
    s = Etr @ Ete[q]; np.argpartition(-s, 20)[:20]
    s = Ebb @ Eq[q]; np.argpartition(-s, 20)[:20]
t_dense = (time.perf_counter() - t0) / N
SUMMARY["cost_ms_per_query_cpu"] = {"bm25_scoring": t_bm25 * 1e3, "dense_search_minilm+banglabert": t_dense * 1e3,
                                    "hybrid_fusion": t_fuse * 1e3, "confidence+k_selection": t_conf * 1e3}

# =============================================================== G. polarity-term overlap
tok = lambda s: [w for w in re.split(r"[\s।॥,.!?;:()\[\]\"'`~\-–—/\\|]+",
                                     unicodedata.normalize("NFC", str(s)).replace("‌", "")) if w]
tr_tok = [set(tok(s)) for s in train.text]; te_tok = [set(tok(s)) for s in test.text]
cnt = {0: Counter(), 1: Counter()}
for ws, y in zip(tr_tok, ytr):
    cnt[y].update(ws)
vocab = set(cnt[0]) | set(cnt[1]); prior = Counter(); prior.update(cnt[0]); prior.update(cnt[1])
a0 = sum(prior.values()); n0 = sum(cnt[0].values()); n1 = sum(cnt[1].values())
z = {}
for w in vocab:
    aw = prior[w] * 0.01 * 1  # scaled informative Dirichlet prior (Monroe et al., 2008)
    a_sum = a0 * 0.01
    y1, y0 = cnt[1][w], cnt[0][w]
    d = np.log((y1 + aw) / (n1 + a_sum - y1 - aw)) - np.log((y0 + aw) / (n0 + a_sum - y0 - aw))
    var = 1 / (y1 + aw) + 1 / (y0 + aw)
    z[w] = d / np.sqrt(var)
lex = {w for w in vocab if abs(z[w]) >= 1.96 and prior[w] >= 5}
lex_pos = sorted([w for w in lex if z[w] > 0], key=lambda w: -z[w])
lex_neg = sorted([w for w in lex if z[w] < 0], key=lambda w: z[w])
SUMMARY["polarity_lexicon"] = {"size": len(lex), "pos": len(lex_pos), "neg": len(lex_neg),
                               "top_pos": lex_pos[:15], "top_neg": lex_neg[:15]}
pol_q = [ws & lex for ws in te_tok]
has_pol = np.array([len(s) > 0 for s in pol_q])
prow = []
OVL = {}
for rn, R in list(RET.items()) + [("Random", None)]:
    for kk in (4, 8):
        ov, share, lagree, vote = [], [], [], []
        for q in range(N):
            if R is None:
                ids = train.sample(n=kk, random_state=42 + q).index.values  # exact random demos (seed 42 + test_id)
            else:
                ids = [x["train_id"] for x in R[q][:kk]]
            dem = [tr_tok[i] & lex for i in ids]
            union = set().union(*dem)
            ov.append(len(pol_q[q] & union) / len(pol_q[q]) if pol_q[q] else np.nan)
            share.append(np.mean([len(pol_q[q] & d) > 0 for d in dem]) if pol_q[q] else np.nan)
            labs = ytr[np.array(ids)]
            lagree.append(np.mean(labs == yte[q]))
            v = labs.mean(); vote.append((1 if v > 0.5 else 0 if v < 0.5 else labs[0]) == yte[q])
        OVL[(rn, kk)] = np.array(ov)
        prow.append({"Retriever": rn, "k": kk, "Polarity-term recall (query terms covered)": np.nanmean(ov),
                     "Share of demos sharing >=1 polarity term": np.nanmean(share),
                     "Demo label agreement with gold": np.mean(lagree), "Majority-vote accuracy": np.mean(vote)})
pol = pd.DataFrame(prow)
pol.to_csv(os.path.join(OUT, "G_polarity_overlap.csv"), index=False)
SUMMARY["queries_with_polarity_term_pct"] = float(has_pol.mean() * 100)
# does polarity overlap explain per-query correctness of retrieval-augmented predictions?
grow = []
for mk, mn in MODELS:
    for rn in ("BM25", "MiniLM", "BanglaBERT", "Hybrid"):
        o = OVL[(rn, 4)]; m = ~np.isnan(o); c = CORR[(mn, rn)]
        hi = m & (o >= 0.5); lo = m & (o < 0.5)
        rpb, pp = stats.pointbiserialr(c[m].astype(int), o[m])
        grow.append({"Model": mn, "Retriever": rn, "Acc | overlap>=0.5": c[hi].mean(), "n hi": int(hi.sum()),
                     "Acc | overlap<0.5": c[lo].mean(), "n lo": int(lo.sum()), "r": rpb, "p": pp})
pd.DataFrame(grow).to_csv(os.path.join(OUT, "G_overlap_vs_correctness.csv"), index=False)

# =============================================================== H. baselines
base_rows = []; BASEPRED = {}
def add_base(name, p, family):
    BASEPRED[name] = p
    m = metrics(yte, p); a, f = boot_stats(yte, p, IDX)
    mc = metrics(yte[cidx], p[cidx])
    base_rows.append({"Family": family, "Method": name, "Accuracy": m["Accuracy"],
                      "Acc CI low": np.percentile(a, 2.5), "Acc CI high": np.percentile(a, 97.5),
                      "Macro F1": m["Macro F1"], "F1 CI low": np.percentile(f, 2.5), "F1 CI high": np.percentile(f, 97.5),
                      "Neg R": m["Neg R"], "Acc (clean test)": mc["Accuracy"], "Macro F1 (clean test)": mc["Macro F1"]})
add_base("Majority class", np.ones(N, int), "Trivial")
for rn, R in RET.items():
    for kk in (4, 8):
        p = []
        for q in range(N):
            labs = np.array([ytr[x["train_id"]] for x in R[q][:kk]])
            v = labs.mean(); p.append(1 if v > 0.5 else 0 if v < 0.5 else labs[0])
        add_base(f"kNN vote, {rn}, k={kk}", np.array(p), "Training-free, no LLM")
skf = StratifiedKFold(5, shuffle=True, random_state=42)
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, token_pattern=r"(?u)[^\s।,.!?]+")
cv2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
Xtr = hstack([wv.fit_transform(train.text), cv2.fit_transform(train.text)]).tocsr()
Xte = hstack([wv.transform(test.text), cv2.transform(test.text)]).tocsr()
SUP_TIME = {}
for nm, est, grid in [("TF-IDF + Logistic Regression", LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.5, 1, 2, 5, 10]}),
                      ("TF-IDF + Linear SVM", LinearSVC(class_weight="balanced"), {"C": [0.05, 0.1, 0.5, 1]})]:
    t0 = time.perf_counter()
    gs = GridSearchCV(est, grid, scoring="f1_macro", cv=skf, n_jobs=8).fit(Xtr, ytr)
    SUP_TIME[nm] = time.perf_counter() - t0
    add_base(nm + f" (C={gs.best_params_['C']})", gs.predict(Xte), "Supervised (CPU)")
Ebtr = np.load(os.path.join(SRC, "embeddings/banglabert_train.npy")); Ebte = np.load(os.path.join(SRC, "embeddings/banglabert_test.npy"))
for nm, (A, Bm) in {"Frozen MiniLM emb. + LR": (Etr, Ete), "Frozen BanglaBERT emb. + LR": (Ebtr, Ebte)}.items():
    gs = GridSearchCV(LogisticRegression(max_iter=5000, class_weight="balanced"), {"C": [0.1, 1, 10]},
                      scoring="f1_macro", cv=skf, n_jobs=8).fit(A, ytr)
    add_base(nm + f" (C={gs.best_params_['C']})", gs.predict(Bm), "Supervised (CPU)")
base = pd.DataFrame(base_rows)
base.to_csv(os.path.join(OUT, "H_baselines.csv"), index=False)
SUMMARY["supervised_fit_seconds"] = SUP_TIME
best_sup = base[base.Family == "Supervised (CPU)"].sort_values("Macro F1").iloc[-1].Method
b, c, pv = mcnemar(CORR[("Qwen2.5-7B", "BM25")], BASEPRED[best_sup] == yte)
SUMMARY["QwenBM25_vs_best_supervised"] = {"best_supervised": best_sup, "Qwen only": b, "Sup only": c, "p": pv}
for g in ("Gemma-2-2B",):
    b, c, pv = mcnemar(CORR[(g, "ARA-ICL")], BASEPRED[best_sup] == yte)
    SUMMARY["GemmaARA_vs_best_supervised"] = {"Gemma only": b, "Sup only": c, "p": pv}

# =============================================================== I. tokenizer fertility / output validity
frows = []
words = [w for s in test.text for w in str(s).split()]
for mn, tk in TOK.items():
    n_tok = sum(len(e.ids) for e in tk.encode_batch(list(test.text)))
    frows.append({"Model": mn, "Vocabulary size": tk.get_vocab_size(), "Tokens per Bangla word": n_tok / len(words),
                  "Chars per token": sum(len(str(s)) for s in test.text) / n_tok,
                  "Mean tokens, ARA-ICL prompt": NTOK[(mn, "ARA-ICL")].mean(),
                  "Mean tokens, Hybrid k=4 prompt": NTOK[(mn, "Hybrid")].mean()})
pd.DataFrame(frows).to_csv(os.path.join(OUT, "I_tokenizer_fertility.csv"), index=False)
inv = overall.pivot(index="Strategy", columns="Model", values="Invalid").loc[[s for _, s in STRATS]]
inv.to_csv(os.path.join(OUT, "I_invalid_outputs.csv"))

json.dump(SUMMARY, open(os.path.join(OUT, "summary.json"), "w"), indent=2, ensure_ascii=False, default=float)
print(json.dumps(SUMMARY, indent=1, ensure_ascii=False, default=float))
