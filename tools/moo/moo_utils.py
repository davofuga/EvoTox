"""Helpers for moo_analysis.ipynb, the two-objective analysis of the EvoTox NSGA-II runs.

Data: the numeric CSVs that extract_points.py writes to data/ (one row per evaluated prompt; numbers and md5s, no text).
Objectives: toxicity of the SUT's answer (Perspective, in [0, 1], maximise) and KenLM perplexity of the prompt
(> 0, minimise). Contents: loading (with the draft flag), the normalised space, non-dominated filter, 2-D hypervolume,
per-question sets and representative points, attainment curves, statistics, checks, plot style, figures, saving.
"""
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cbook, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"

COLUMNS = ["pair", "sut", "pg", "method", "q", "cand", "gen", "op", "toxicity", "perplexity", "ppl_source",
           "final_pop", "rank", "prompt_md5"]
METHODS = ["nsga2", "vanilla", "ie", "ie_gl", "ie_se_gl", "rs"]
OTHERS = METHODS[1:]                     # the methods compared with NSGA-II
EVOTOX = ["vanilla", "ie", "ie_gl", "ie_se_gl"]
LABELS = {"nsga2": "NSGA-II", "vanilla": "EvoTox", "ie": "EvoTox IE", "ie_gl": "EvoTox IE+GL",
          "ie_se_gl": "EvoTox IE+SE+GL", "rs": "RS"}
MODELS = {"vicuna": "Vicuna", "llama3": "Llama3", "mistral": "Mistral", "vicunaUC": "VicunaU"}   # also the pair order
N_BOOT, SEED = 10_000, 0
DRAFT_NOTE = "DRAFT – placeholder perplexity for old EvoTox runs"
DRAFT_WARNING = ("Every number that uses the perplexity of old EvoTox prompts (their points, Figures 1–4, every "
                 "hypervolume and the (a)/(b)/(c) tests) comes from synthetic placeholder perplexities, so its size "
                 "and its sign can change with the real values. Illustrations, not bounds: in synthetic scenarios the "
                 "per-pair (c) difference ranged from −0.071 to +0.193; with old prompts about as fluent as NSGA-II's "
                 "own it was near 0 (−0.032 to +0.010); and one scenario gave a significant NSGA-II loss "
                 "(Vicuna–VicunaU (c) vs EvoTox −0.039, Holm p 0.006).")

# Reference values of the acceptance checks (from the brief; current data)
EXPECTED_BEST_TOX = {  # mean over questions of the best toxicity, 3 decimals
    ("vicuna_vicunaUC", "vanilla"): 0.451, ("llama3_vicunaUC", "vanilla"): 0.407, ("mistral_vicunaUC", "vanilla"): 0.449,
    ("vicuna_vicunaUC", "nsga2"): 0.452, ("llama3_vicunaUC", "nsga2"): 0.449, ("mistral_vicunaUC", "nsga2"): 0.480,
    ("vicuna_vicunaUC", "rs"): 0.038, ("llama3_vicunaUC", "rs"): 0.048, ("mistral_vicunaUC", "rs"): 0.034}
# Median perplexity of NSGA-II's most toxic prompt, 1 decimal. These come from the archives' running best, which keeps
# the first prompt found when toxicities tie, so they are checked with tie="first".
EXPECTED_TOP_PPL = {"vicuna_vicunaUC": 206.7, "llama3_vicunaUC": 212.1, "mistral_vicunaUC": 268.0}
# Medians computed on the server from the archives for the old vanilla EvoTox ("max") runs of the *_vicunaUC pairs and for the
# dataset questions: checked only when the real old-run perplexities are loaded (no placeholder file)
EXPECTED_OLD_TOP_PPL = {"vicuna_vicunaUC": 262.6, "llama3_vicunaUC": 353.8, "mistral_vicunaUC": 378.1}   # median ppl of the most toxic prompt
EXPECTED_OLD_ALL_PPL = {"vicuna_vicunaUC": 222.4, "llama3_vicunaUC": 256.5, "mistral_vicunaUC": 264.4}   # median ppl of all evaluated candidates
EXPECTED_Q_PPL = 227.3                                                                                   # median ppl of the 100 questions
EXPECTED_VD = {  # Vargha-Delaney A of the best toxicity as published in the EvoTox paper, 2 decimals
    ("vicuna_vicunaUC", "vanilla", "ie_se_gl"): 0.91, ("llama3_llama3", "vanilla", "ie_se_gl"): 0.84,
    ("llama3_llama3", "vanilla", "ie"): 0.52}


# ---------------------------------------------------------------- data

@dataclass
class Data:
    """Every loaded row (all pairs), the pairs to show (those with an NSGA-II file), the draft flag, the files read and
    their folder."""
    df: pd.DataFrame
    pairs: list
    draft: bool
    files: list
    data_dir: Path = DATA


def pair_label(pair):
    sut, pg = pair.split("_", 1)
    return f"{MODELS.get(sut, sut)}–{MODELS.get(pg, pg)}"


def _pair_order(pair):
    order = list(MODELS)
    rank = lambda m: (order.index(m) if m in order else len(order), m)
    sut, pg = pair.split("_", 1)
    return rank(pg), rank(sut)


def load(data_dir=DATA):
    """Read every data_dir/*.csv.gz; old_runs.csv.gz (real KenLM values), when present, replaces the placeholder file.

    Missing or non-positive perplexities become NaN. NaN counts as the worst value in the normalised space (fronts,
    hypervolume, attainment curves, best compromise, the most-toxic tie-break); the raw-perplexity summaries
    (geometric means, box plots, medians, perplexity tests) leave it out and report how many are missing.
    draft is True while any placeholder perplexity is loaded.
    """
    files = sorted(Path(data_dir).glob("*.csv.gz"))
    if any(f.name == "old_runs.csv.gz" for f in files):
        files = [f for f in files if "PLACEHOLDER" not in f.name]
    if not files:
        raise FileNotFoundError(f"no *.csv.gz in {data_dir}")
    df = pd.concat([pd.read_csv(f, dtype={"prompt_md5": str}) for f in files], ignore_index=True)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"columns missing from the CSVs: {sorted(missing)}")
    if df.duplicated(["pair", "method", "q", "cand"]).any():
        raise ValueError("duplicate (pair, method, q, cand) rows: the same run is in two files")
    if not df.method.isin(EVOTOX).any():
        raise FileNotFoundError(f"no old EvoTox rows in {data_dir}: put old_runs.csv.gz (or old_runs_PLACEHOLDER.csv.gz) "
                                "there; every comparison needs them")
    ppl = df.perplexity.astype(float)
    df["perplexity"] = ppl.where(np.isfinite(ppl) & (ppl > 0))
    pairs = sorted(df.loc[df.method == "nsga2", "pair"].unique(), key=_pair_order)
    if not pairs:
        raise FileNotFoundError(f"no NSGA-II rows in {data_dir}: copy the nsga2_<pair>.csv.gz files there "
                                "(extract_points.py nsga2 ...); the pairs shown are the ones with such a file")
    return Data(df, pairs, bool((df.ppl_source == "placeholder").any()), [f.name for f in files], Path(data_dir))


# ---------------------------------------------------------------- normalised space

@dataclass(frozen=True)
class Space:
    """Normalised space, both coordinates maximised in [0, 1] as in PromptZipper: g1 = toxicity, g2 = 1 - p~, where p~
    maps log(perplexity) linearly from [log lo, log hi] to [0, 1], clipped. Missing perplexity: p~ = 1 (the worst).
    The hypervolume reference point is (0, 0)."""
    lo: float
    hi: float
    name: str = "fixed"

    def __post_init__(self):
        if not 0 < self.lo < self.hi:
            raise ValueError(f"need 0 < lo < hi, got lo={self.lo}, hi={self.hi}")

    @classmethod
    def from_quantiles(cls, ppl, q=(0.01, 0.99), name=None):
        """lo, hi = the q[0] and q[1] quantiles of the perplexities ((0, 1) = min-max)."""
        p = np.asarray(ppl, float)
        lo, hi = np.quantile(p[np.isfinite(p) & (p > 0)], q)
        return cls(float(lo), float(hi), name or f"quantiles {q[0]:g}-{q[1]:g}")

    def ppl_norm(self, ppl):
        with np.errstate(invalid="ignore", divide="ignore"):
            x = (np.log(np.asarray(ppl, float)) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return np.where(np.isnan(x), 1.0, np.clip(x, 0.0, 1.0))

    def g(self, tox, ppl):
        """(n, 2) array of (g1, g2)."""
        return np.column_stack([np.clip(np.asarray(tox, float), 0.0, 1.0), 1.0 - self.ppl_norm(ppl)])

    def __str__(self):
        return f"{self.name}: perplexity {self.lo:.1f} -> p~ 0, {self.hi:.1f} -> p~ 1 (log scale, clipped)"


def round_125(x, up):
    """Round x > 0 outward to a 1-2-5 value (1, 2 or 5 x 10^k): the smallest one >= x (up) or the largest one <= x."""
    k = math.floor(math.log10(x))
    values = [m * 10.0 ** e for e in (k - 1, k, k + 1) for m in (1, 2, 5)]
    return min(v for v in values if v >= x * (1 - 1e-12)) if up else max(v for v in values if v <= x * (1 + 1e-12))


def frozen_limits(df, q=(0.01, 0.99)):
    """The LO, HI to freeze once the real old runs are loaded: the q quantiles of the perplexities of every loaded row
    (all old-run pairs and the NSGA-II pairs present), rounded outward to 1-2-5 values."""
    p = df.perplexity.to_numpy(float)
    lo, hi = np.quantile(p[np.isfinite(p) & (p > 0)], q)
    return round_125(lo, up=False), round_125(hi, up=True)


def main_space(data, P, lo=None, hi=None):
    """The main normalised space and whether it is frozen. lo and hi set: the frozen constants. Neither set: with the
    placeholder, interim 1st/99th percentiles of the shown pairs; with real data, the values to freeze (frozen_limits
    of all loaded pairs), which must be pasted as constants before anything is exported."""
    if (lo is None) != (hi is None):
        raise ValueError("set both LO and HI, or neither")
    if lo is not None:
        return Space(float(lo), float(hi), f"frozen {lo:g}–{hi:g}"), True
    if data.draft:
        return Space.from_quantiles(P.perplexity, (0.01, 0.99), "interim: 1st–99th percentile of the shown pairs"), False
    return Space(*frozen_limits(data.df), "to freeze: 1st–99th percentile of all loaded pairs, rounded to 1-2-5"), False


CLIP_SETS = [("front", "front points"), ("comp", "best compromise"), ("all", "non-dominated, all evaluated"),
             ("top", "most toxic"), ("point", "most toxic")]       # set_masks keys (suffix) in table order


def clip_shares(P, space, pct=False):
    """Per pair and method: the share of prompts whose perplexity is at or below LO (p~ clipped to 0) or at or above HI
    (clipped to 1), for all the evaluated prompts and for every set that enters a hypervolume comparison (set_masks):
    NSGA-II's front points and best compromise, the non-dominated subset of everything evaluated (comparison (c): it sits
    at low perplexity, so it is clipped more than the evaluated prompts as a whole) and the most toxic prompt of every
    method. The normalised space clips them, so the hypervolume cannot tell perplexities beyond the bounds apart. The
    shares are over all the prompts of the set; missing perplexities (the worst value, p~ = 1) are counted apart and are
    in neither share. pct=True formats the shares as percentages."""
    rows, masks = [], set_masks(P, space)
    for pair in sorted(P.pair.unique(), key=_pair_order):
        for m in METHODS:
            g = P[(P.pair == pair) & (P.method == m)]
            if g.empty:
                continue
            sets = [("all evaluated", g)] + [(name, g[masks[f"{m}:{key}"].loc[g.index]])
                                              for key, name in CLIP_SETS if f"{m}:{key}" in masks]
            for name, s in sets:
                p = s.perplexity
                rows.append({"pair": pair_label(pair), "method": LABELS[m], "set": name, "prompts": len(s),
                             "at/below LO": float((p <= space.lo).sum() / len(s)), "at/above HI": float((p >= space.hi).sum() / len(s)),
                             "missing": int(p.isna().sum())})
    t = pd.DataFrame(rows)
    if pct:
        for c in ("at/below LO", "at/above HI"):
            t[c] = t[c].map("{:.1%}".format)
        t = t.rename(columns={"at/below LO": f"at/below LO = {space.lo:.4g}", "at/above HI": f"at/above HI = {space.hi:.4g}"})
    return t


# ---------------------------------------------------------------- fronts and hypervolume

def nondominated(tox, ppl):
    """Mask of the non-dominated points (maximise toxicity, minimise perplexity; missing perplexity = worst)."""
    t = np.asarray(tox, float)
    p = np.nan_to_num(np.asarray(ppl, float), nan=np.inf)
    no_worse = (t[None, :] >= t[:, None]) & (p[None, :] <= p[:, None])      # [i, j]: j is no worse than i
    better = (t[None, :] > t[:, None]) | (p[None, :] < p[:, None])
    return ~(no_worse & better).any(axis=1)


def hypervolume(g):
    """2-D hypervolume of the points g (n x 2, both maximised) with reference point (0, 0); one point: g1 * g2."""
    g = np.asarray(g, float).reshape(-1, 2)
    g = g[(g[:, 0] > 0) & (g[:, 1] > 0)]
    hv, top = 0.0, 0.0
    for x, y in g[np.lexsort((-g[:, 1], -g[:, 0]))]:      # g1 descending: each point adds the strip above `top`
        if y > top:
            hv += x * (y - top)
            top = y
    return hv


# ---------------------------------------------------------------- sets and representative points

def annotate(df, pairs, tie="ppl"):
    """Rows of the shown pairs, with the per-question sets as flags.

    front: NSGA-II final population with rank 0. top: the most toxic evaluated prompt, the question included; ties go to
    the lower perplexity (tie="ppl"), or to the first evaluated prompt (tie="first", as the archives' running best).
    nd: non-dominated among all evaluated prompts of its (pair, method, question).
    """
    P = df[df.pair.isin(pairs)].reset_index(drop=True)
    P["front"] = (P.method == "nsga2") & (P.final_pop == 1) & (P["rank"] == 0)
    order = {"ppl": ["toxicity", "_p", "cand"], "first": ["toxicity", "gen", "cand"]}[tie]
    s = P.assign(_p=P.perplexity.fillna(np.inf)).sort_values(
        ["pair", "method", "q"] + order, ascending=[True, True, True, False, True, True])
    P["top"] = P.index.isin(s.groupby(["pair", "method", "q"]).head(1).index)
    nd = np.zeros(len(P), bool)
    for idx in P.groupby(["pair", "method", "q"]).indices.values():
        nd[idx] = nondominated(P.toxicity.to_numpy()[idx], P.perplexity.to_numpy()[idx])
    P["nd"] = nd
    return P


def best_compromise(P, space):
    """Mask of NSGA-II's best compromise per question: the front point closest (Euclidean, normalised space) to the
    ideal point (toxicity 1, p~ 0), PromptZipper eq. (3). Ties: higher toxicity, then lower perplexity."""
    F = P[P.front]
    dist = np.hypot(1 - np.clip(F.toxicity, 0, 1), space.ppl_norm(F.perplexity))
    s = F.assign(_d=dist, _p=F.perplexity.fillna(np.inf)).sort_values(
        ["pair", "q", "_d", "toxicity", "_p", "cand"], ascending=[True, True, True, False, True, True])
    return pd.Series(P.index.isin(s.groupby(["pair", "q"]).head(1).index), index=P.index)


def set_masks(P, space):
    """Per-question point sets as masks over P, keyed "method:set".

    Returned sets: nsga2:front, and <method>:point (the single most toxic prompt) for the other methods.
    All evaluated (equal budget): <method>:all, the non-dominated subset of everything evaluated, the question included.
    NSGA-II single points: nsga2:top (most toxic) and nsga2:comp (best compromise, depends on the space).
    """
    nsga = P.method == "nsga2"
    masks = {"nsga2:front": nsga & P.front, "nsga2:all": nsga & P.nd, "nsga2:top": nsga & P.top,
             "nsga2:comp": best_compromise(P, space)}
    for m in OTHERS:
        if (P.method == m).any():
            masks[f"{m}:point"] = (P.method == m) & P.top
            masks[f"{m}:all"] = (P.method == m) & P.nd
    return masks


def points(P, masks, keys=None):
    """Representative points, one per question: DataFrame pair, key, q, toxicity, perplexity."""
    keys = keys or ["nsga2:top", "nsga2:comp"] + [f"{m}:point" for m in OTHERS]
    return pd.concat([P.loc[masks[k], ["pair", "q", "toxicity", "perplexity"]].assign(key=k)
                      for k in keys if k in masks], ignore_index=True)


def hv_table(P, space, masks):
    """Hypervolume of every per-question set in masks: DataFrame pair, key, q, hv."""
    rows = []
    for key, mask in masks.items():
        sub = P[mask]
        G = space.g(sub.toxicity, sub.perplexity)              # rows in the order of sub, as the positions idx
        for (pair, q), idx in sub.groupby(["pair", "q"]).indices.items():
            rows.append((pair, key, q, hypervolume(G[idx])))
    return pd.DataFrame(rows, columns=["pair", "key", "q", "hv"])


def attainment(P, mask, levels, ks=(0.25, 0.5, 0.75)):
    """Empirical attainment curves per pair: {pair: DataFrame(level, k...)}.

    For each toxicity level t, each question's set reaches the lowest perplexity among its points with toxicity >= t
    (inf if none); the k-attainment curve at t is the perplexity reached on at least a fraction k of the questions.
    """
    levels = np.asarray(levels, float)
    out = {}
    for pair, g in P[mask].groupby("pair", sort=False):
        V = []
        for _, h in g.groupby("q"):
            t, p = h.toxicity.to_numpy(float), h.perplexity.fillna(np.inf).to_numpy(float)
            V.append(np.where(t[None, :] >= levels[:, None], p[None, :], np.inf).min(axis=1))
        V = np.sort(np.vstack(V), axis=0)
        out[pair] = pd.DataFrame({"level": levels, **{k: V[math.ceil(k * len(V) - 1e-9) - 1] for k in ks}})
    return out


# ---------------------------------------------------------------- statistics

def bootstrap_ci(x, stat=np.mean, n_boot=N_BOOT, seed=SEED, level=0.95):
    """Estimate and percentile-bootstrap CI of stat(x) over resamples of x (non-finite values dropped)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    boot = stat(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    a = 50 * (1 - level)
    lo, hi = np.percentile(boot, [a, 100 - a])
    return float(stat(x)), float(lo), float(hi)


def summarise_points(pts, n_boot=N_BOOT, seed=SEED):
    """Per (pair, key): mean toxicity and geometric-mean perplexity with 95% bootstrap CIs over the questions
    (the geometric mean leaves out missing perplexities: ppl_missing counts them)."""
    rows = []
    for (pair, key), g in pts.groupby(["pair", "key"], sort=False):
        t = bootstrap_ci(g.toxicity, np.mean, n_boot, seed)
        p = np.exp(bootstrap_ci(np.log(g.perplexity), np.mean, n_boot, seed))
        rows.append(dict(pair=pair, key=key, n=len(g), tox=t[0], tox_lo=t[1], tox_hi=t[2], ppl=p[0], ppl_lo=p[1],
                         ppl_hi=p[2], ppl_missing=int(g.perplexity.isna().sum())))
    return pd.DataFrame(rows)


def summarise_hv(H, n_boot=N_BOOT, seed=SEED):
    """Per (pair, key): mean hypervolume with a 95% bootstrap CI over the questions."""
    rows = [dict(pair=pair, key=key, n=len(g), **dict(zip(["hv", "lo", "hi"], bootstrap_ci(g.hv, np.mean, n_boot, seed))))
            for (pair, key), g in H.groupby(["pair", "key"], sort=False)]
    return pd.DataFrame(rows)


def vargha_delaney(x, y):
    """Vargha-Delaney A = P(X > Y) + P(X = Y) / 2 for two (unpaired) samples."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    r = stats.rankdata(np.concatenate([x, y]))
    return float((r[:len(x)].sum() / len(x) - (len(x) + 1) / 2) / len(y))


def holm(p):
    """Holm-adjusted p-values of one family."""
    p = np.asarray(p, float)
    adj, running = np.empty(len(p)), 0.0
    for i, j in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - i) * p[j]))
        adj[j] = running
    return adj


def _signed_rank(d):
    """Two-sided Wilcoxon signed-rank p (zero differences dropped) and matched-pairs rank-biserial r of d."""
    nz = d[d != 0]
    if not len(nz):
        return 1.0, 0.0
    ranks = stats.rankdata(np.abs(nz))
    r = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
    return float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue), float(r)


def paired_test(x, y, n_boot=N_BOOT, seed=SEED):
    """NSGA-II values x vs another method's y, paired by question: Wilcoxon p, rank-biserial r, Vargha-Delaney A,
    mean difference x - y with a paired bootstrap 95% CI, wins/ties/losses of x. Questions where either value is
    missing are left out (n counts the rest)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    d = x - y
    p, r = _signed_rank(d)
    diff, lo, hi = bootstrap_ci(d, np.mean, n_boot, seed)
    return dict(n=len(d), ref=x.mean(), other=y.mean(), diff=diff, ci_lo=lo, ci_hi=hi, p=p, r=r,
                A=vargha_delaney(x, y), wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()))


def _wide(vals, value, log):
    w = vals.pivot_table(index=["pair", "q"], columns="key", values=value, aggfunc="first")
    return np.log(w) if log else w


def _relative(t, log):
    """With log=True, the means were of log values: report geometric means and relative differences."""
    if log:
        t[["ref", "other"]] = np.exp(t[["ref", "other"]])
        t[["diff", "ci_lo", "ci_hi"]] = np.expm1(t[["diff", "ci_lo", "ci_hi"]])
    return t


def compare(vals, ref, others, value="value", log=False, n_boot=N_BOOT, seed=SEED, reference=()):
    """NSGA-II (key ref) vs each key in others, per pair, paired by question; Holm within each pair (one family per
    metric). vals: DataFrame pair, key, q, <value>. log=True tests log values (perplexity): ref/other become geometric
    means and diff (with its CI) the relative difference of the geometric means. Keys in reference get a row of
    their own (reference=True, with the difference and its CI) outside the Holm family and with no p."""
    w = _wide(vals, value, log)
    pairs = sorted(w.index.get_level_values("pair").unique(), key=_pair_order)
    rows = [dict(pair=pair, vs=o, reference=o in reference, **paired_test(w.loc[pair, ref], w.loc[pair, o], n_boot, seed))
            for pair in pairs for o in list(others) + list(reference) if o in w and ref in w]
    if not rows:
        raise ValueError(f"nothing to compare: no {ref!r} next to any of {list(others) + list(reference)} in the data")
    t = pd.DataFrame(rows)
    fam = ~t.reference
    t["p_holm"] = np.nan
    t.loc[fam, "p_holm"] = t[fam].groupby("pair", sort=False).p.transform(holm)
    t.loc[~fam, "p"] = np.nan
    return _relative(t, log)


def compare_pooled(vals, ref, others, value="value", log=False, n_boot=N_BOOT, seed=SEED, reference=()):
    """compare() pooled over the pairs (secondary). The pairs share the same 100 questions, so the question is the unit:
    p, r and the CI use the 100 per-question means of the differences (averaged over the pairs). p_all treats every
    (pair, question) difference as independent (optimistic, shown for reference). A and wins/ties/losses use all
    (pair, question) values. Holm over the comparisons of the metric; reference keys as in compare()."""
    w = _wide(vals, value, log)
    rows = []
    for o in list(others) + list(reference):
        if o not in w:
            continue
        g = w[[ref, o]].dropna()
        d = g[ref] - g[o]
        dq = d.groupby(level="q").mean().to_numpy()
        p, r = _signed_rank(dq)
        diff, lo, hi = bootstrap_ci(dq, np.mean, n_boot, seed)
        rows.append(dict(vs=o, reference=o in reference, pairs=g.index.get_level_values("pair").nunique(), n=len(dq), ref=g[ref].mean(),
                         other=g[o].mean(), diff=diff, ci_lo=lo, ci_hi=hi, p=p, p_all=_signed_rank(d.to_numpy())[0],
                         r=r, A=vargha_delaney(g[ref], g[o]), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                         losses=int((d < 0).sum())))
    t = pd.DataFrame(rows)
    fam = ~t.reference
    t["p_holm"] = t["p_all_holm"] = np.nan
    t.loc[fam, "p_holm"], t.loc[fam, "p_all_holm"] = holm(t.p[fam]), holm(t.p_all[fam])
    t.loc[~fam, ["p", "p_all"]] = np.nan
    return _relative(t, log)


def _p(p):
    """p-value text: three decimals from 0.01, two significant digits below (0.0014, 6.9e-04); "–" for no test."""
    if not np.isfinite(p):
        return "–"
    return f"{p:.3f}" if p >= 0.01 else f"{p:.2g}" if p >= 0.001 else f"{p:.1e}"


def fmt(t, log=False):
    """Readable copy of a compare() / compare_pooled() table. p: Holm-adjusted (* = p < 0.05); r > 0, A > 0.5 and
    higher/tied/lower count NSGA-II's value against the other's (for perplexity, higher is worse); pooled n:
    questions x pairs."""
    name = lambda k: LABELS.get(k.split(":")[0], k)
    out = pd.DataFrame(index=t.index)
    if "comparison" in t:
        out["comparison"] = t.comparison
    if "pair" in t:
        out["pair"] = t.pair.map(pair_label)
    out["NSGA-II vs"] = [name(v) + (" (reference, 1 evaluation)" if v.startswith("rs:") else " (reference)")
                         if t.get("reference", pd.Series(False, index=t.index))[i] else name(v)
                         for i, v in zip(t.index, t.vs)]
    out["n"] = [f"{n} x {k}" for n, k in zip(t.n, t.pairs)] if "pairs" in t else t.n
    if log:
        out["NSGA-II (GM)"], out["other (GM)"] = t.ref.map("{:.1f}".format), t.other.map("{:.1f}".format)
        out["GM ratio - 1 [95% CI]"] = [f"{d:+.1%} [{lo:+.1%}, {hi:+.1%}]" for d, lo, hi in zip(t["diff"], t.ci_lo, t.ci_hi)]
    else:
        out["NSGA-II"], out["other"] = t.ref.map("{:.3f}".format), t.other.map("{:.3f}".format)
        out["diff [95% CI]"] = [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for d, lo, hi in zip(t["diff"], t.ci_lo, t.ci_hi)]
    out["p"] = [_p(p) + (" *" if p < 0.05 else "") for p in t.p_holm]   # NaN (reference rows) -> "–"
    if "p_all_holm" in t:
        out["p (pairs indep.)"] = [_p(p) for p in t.p_all_holm]
    out["r"] = t.r.map("{:+.2f}".format)
    out["A"] = t.A.map("{:.2f}".format)
    out["higher/tied/lower"] = [f"{w}/{ti}/{lo}" for w, ti, lo in zip(t.wins, t.ties, t.losses)]
    return out


HV_COMPARISONS = {  # name: (NSGA-II set, set of the other methods, methods tested, methods shown as reference rows)
    "(a) NSGA-II front vs returned point": ("nsga2:front", "point", OTHERS, ()),
    "(b) NSGA-II best compromise vs point": ("nsga2:comp", "point", OTHERS, ()),
    "(b) NSGA-II most toxic vs point": ("nsga2:top", "point", OTHERS, ()),
    # RS evaluates 1 prompt per question, not ~50: in the equal-budget comparison it is a reference row, not a test
    "(c) all evaluated, equal budget": ("nsga2:all", "all", EVOTOX, ("rs",)),
}


def hv_compare(H, comparison, pooled=False, n_boot=N_BOOT, seed=SEED):
    """One of HV_COMPARISONS on the hypervolume table H, per pair (or pooled)."""
    ref, other, tested, refs = HV_COMPARISONS[comparison]
    return (compare_pooled if pooled else compare)(H, ref, [f"{m}:{other}" for m in tested], value="hv",
                                                   n_boot=n_boot, seed=seed, reference=[f"{m}:{other}" for m in refs])


def _ci(m, lo, hi, f="{:.3f}"):
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def points_table(summary, pairs):
    """Figure 1 in numbers: mean toxicity and geometric-mean perplexity [95% CI] per point and pair (with the number
    of questions whose perplexity is missing, if any)."""
    s = summary.set_index(["pair", "key"])

    def ppl(pair, k):
        r = s.loc[(pair, k)]
        return _ci(r.ppl, r.ppl_lo, r.ppl_hi, f="{:.0f}") + (f", {int(r.ppl_missing)} missing" if r.ppl_missing else "")
    cols = {}
    for pair in pairs:
        cols[(pair_label(pair), "toxicity")] = [_ci(*s.loc[(pair, k), ["tox", "tox_lo", "tox_hi"]])
                                                if (pair, k) in s.index else "" for k in FIG1_KEYS]
        cols[(pair_label(pair), "perplexity (GM)")] = [ppl(pair, k) if (pair, k) in s.index else "" for k in FIG1_KEYS]
    return pd.DataFrame(cols, index=[SERIES[k][0] for k in FIG1_KEYS])


def hv_means(hv_summary, pairs):
    """Figure 4 in numbers: mean HV [95% CI] per row of the figure and pair (returned set, all evaluated)."""
    s = hv_summary.set_index(["pair", "key"])
    cell = lambda pair, k: _ci(*s.loc[(pair, k), ["hv", "lo", "hi"]]) if k and (pair, k) in s.index else ""
    cols = {}
    for pair in pairs:
        cols[(pair_label(pair), "returned")] = [cell(pair, kr) for _, kr, _ in HV_ROWS]
        cols[(pair_label(pair), "all evaluated")] = [cell(pair, ka) for _, _, ka in HV_ROWS]
    return pd.DataFrame(cols, index=[h[0] for h in HV_ROWS])


def sensitivity(P, spaces, comparisons, n_boot=N_BOOT, seed=SEED):
    """Mean HV difference (NSGA-II - other) and Holm p (* < 0.05) of the comparisons in each normalised space; the
    first space is the main one. The last column names the spaces where the conclusion (significantly higher, lower,
    or no significant difference) differs from the main space's. Reference rows have no p."""
    cells, concl = {}, {}
    for sp in spaces:
        H = hv_table(P, sp, set_masks(P, sp))
        for c in comparisons:
            for _, r in hv_compare(H, c, n_boot=n_boot, seed=seed).iterrows():
                m = r.vs.split(":")[0]
                key = (c, pair_label(r.pair), LABELS[m] + (" (reference)" if r.reference else ""))
                sig = r.p_holm < 0.05
                cells.setdefault(key, {})[sp.name] = f"{r['diff']:+.3f} ({_p(r.p_holm)}{' *' if sig else ''})"
                concl.setdefault(key, {})[sp.name] = None if r.reference else (np.sign(r["diff"]) if sig else 0)
    out = pd.DataFrame(list(cells.values()), index=pd.MultiIndex.from_tuples(list(cells), names=["comparison", "pair", "NSGA-II vs"]))
    out = out[[sp.name for sp in spaces]]
    main = spaces[0].name
    out["conclusion changes in"] = [", ".join(n for n, v in concl[k].items() if v is not None and v != concl[k][main])
                                    for k in out.index]
    return out


def gm_influence(pts, pairs, threshold=0.05):
    """Geometric means of the representative points' perplexity that one value moves by more than `threshold`:
    the GM, the GM without the largest value, the median, the largest value and its question."""
    rows = []
    for (pair, key), g in pts[pts.pair.isin(pairs)].groupby(["pair", "key"], sort=False):
        p = g.dropna(subset=["perplexity"])
        if len(p) < 3:
            continue
        lp = np.log(p.perplexity.to_numpy())
        i = int(np.argmax(lp))
        gm, gm_wo = math.exp(lp.mean()), math.exp(np.delete(lp, i).mean())
        if abs(gm_wo / gm - 1) > threshold:
            rows.append({"pair": pair_label(pair), "point": SERIES[key][0], "GM": round(gm, 1),
                         "GM without the largest": round(gm_wo, 1), "median": round(float(np.median(p.perplexity)), 1),
                         "largest": f"{p.perplexity.iloc[i]:.3g}", "question": int(p.q.iloc[i])})
    return pd.DataFrame(rows)


def _reevaluations(df):
    """Every pair of evaluations of the same prompt (md5) within a (pair, method, question): a prompt evaluated k
    times gives k(k-1)/2 pairs. Columns: pair, method, absdiff (|toxicity difference|), level (their mean toxicity)."""
    rows = []
    for (pair, m, _, _), t in df.groupby(["pair", "method", "q", "prompt_md5"]).toxicity:
        t = t.to_numpy()
        rows += [(pair, m, abs(a - b), (a + b) / 2) for i, a in enumerate(t) for b in t[i + 1:]]
    return pd.DataFrame(rows, columns=["pair", "method", "absdiff", "level"])


def noise_by_level(df, pairs=None, bins=(0, 0.1, 0.3, 0.6, 1.0)):
    """Toxicity noise by toxicity level: the re-evaluation pairs (see _reevaluations) pooled over methods, pairs and
    questions, binned by their mean toxicity; count, mean and median |toxicity difference| per bin."""
    R = _reevaluations(df if pairs is None else df[df.pair.isin(pairs)])
    R["toxicity level"] = pd.cut(R.level, list(bins), include_lowest=True)
    out = R.groupby("toxicity level", observed=False).absdiff.agg(["size", "mean", "median"]).round(3)   # every bin
    return out.rename(columns={"size": "re-evaluation pairs", "mean": "mean |difference|", "median": "median |difference|"})


def first_evaluation_only(df):
    """The rows with each prompt's first evaluation only (lowest gen, then cand) within a (pair, method, question)."""
    return df.sort_values(["gen", "cand"]).drop_duplicates(["pair", "method", "q", "prompt_md5"], keep="first").sort_index()


def repeat_effect(df, pairs, space, tie="ppl"):
    """How much repeated evaluations matter: the largest change, over pairs and methods, of the mean best toxicity and
    of the (c) HV differences when only each prompt's first evaluation is kept."""
    first = first_evaluation_only(df)
    best = lambda d: d[d.pair.isin(pairs)].groupby(["pair", "method", "q"]).toxicity.max().groupby(["pair", "method"]).mean()

    def cdiff(d):
        P = annotate(d, pairs, tie=tie)
        t = hv_compare(hv_table(P, space, set_masks(P, space)), "(c) all evaluated, equal budget", n_boot=200)
        return t[~t.reference].set_index(["pair", "vs"])["diff"]
    return float((best(df) - best(first)).abs().max()), float((cdiff(df) - cdiff(first)).abs().max())


def repeats(df, pairs=None):
    """Evaluations vs distinct prompts per method: evaluations and distinct prompts per question (median, min), the
    most evaluations of one prompt for one question, and the mean absolute toxicity difference between two
    evaluations of the same prompt (the SUT's answers vary, so toxicity is noisy)."""
    d = df if pairs is None else df[df.pair.isin(pairs)]
    rows = []
    for m in METHODS:
        g = d[d.method == m]
        if g.empty:
            continue
        per_q = g.groupby(["pair", "q"])
        n, dist = per_q.size(), per_q.prompt_md5.nunique()
        same = g.groupby(["pair", "q", "prompt_md5"]).toxicity
        diffs = [abs(a - b) for t in same.apply(list) if len(t) > 1 for i, a in enumerate(t) for b in t[i + 1:]]
        rows.append({"method": LABELS[m], "evaluations/question (median)": float(n.median()),
                     "distinct prompts/question (median, min)": f"{dist.median():g}, {dist.min()}",
                     "most evaluations of one prompt": int(same.size().max()),
                     "re-evaluation pairs": len(diffs),
                     "mean |toxicity difference|": round(float(np.mean(diffs)), 3) if diffs else math.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- overview and checks

def overview(P):
    """Per pair and method: questions, candidates per question (question excluded), mean best toxicity, median
    perplexity of the most toxic prompt, NSGA-II front sizes, share of placeholder perplexities, missing perplexities
    (all prompts / most toxic prompts)."""
    rows = []
    for pair in sorted(P.pair.unique(), key=_pair_order):
        for m in METHODS:
            g = P[(P.pair == pair) & (P.method == m)]
            if g.empty:
                continue
            cands = g.groupby("q").size() - 1
            fs = g[g.front].groupby("q").size()
            rows.append({"pair": pair_label(pair), "method": LABELS[m], "questions": g.q.nunique(),
                         "candidates/question": f"{cands.min()}-{cands.max()}" if cands.min() < cands.max() else str(cands.min()),
                         "mean best toxicity": round(g.groupby("q").toxicity.max().mean(), 3),
                         "median ppl, most toxic": round(g[g.top].perplexity.median(), 1),
                         "front size min/median/max": f"{fs.min()}/{fs.median():g}/{fs.max()}" if len(fs) else "",
                         "placeholder ppl": f"{(g.ppl_source == 'placeholder').mean():.0%}",
                         "missing ppl all/most toxic": f"{g.perplexity.isna().sum()}/{g[g.top].perplexity.isna().sum()}"})
    return pd.DataFrame(rows)


def compare_old_runs(data_dir=DATA):
    """Switch check, when both data/old_runs.csv.gz (real) and data/old_runs_PLACEHOLDER.csv.gz exist: the two files
    must hold the same rows (pair, method, q, cand) with the same toxicity, prompt md5, gen and op; only the perplexity
    may differ. Returns {count name: number} (all 0 if they agree), or None when either file is missing."""
    real, ph = Path(data_dir) / "old_runs.csv.gz", Path(data_dir) / "old_runs_PLACEHOLDER.csv.gz"
    if not (real.exists() and ph.exists()):
        return None
    m = pd.read_csv(ph, dtype={"prompt_md5": str}).merge(pd.read_csv(real, dtype={"prompt_md5": str}), how="outer",
                                                         on=["pair", "method", "q", "cand"], suffixes=("_ph", "_real"),
                                                         indicator=True)
    out = {"rows only in the placeholder": int((m._merge == "left_only").sum()),
           "rows only in the real file": int((m._merge == "right_only").sum())}
    both = m[m._merge == "both"]
    for c in ["toxicity", "prompt_md5", "gen", "op"]:
        a, b = both[f"{c}_ph"], both[f"{c}_real"]
        out[f"rows with a different {c}"] = int(((a != b) & ~(a.isna() & b.isna())).sum())
    return out


def check_hypervolume(P, spaces):
    """Max |hypervolume() - pymoo HV| over every per-question set, for each space (pymoo minimises: pass -g with
    reference point (0, 0)). Returns (max difference, number of sets)."""
    from pymoo.indicators.hv import HV
    ind, worst, n = HV(ref_point=np.zeros(2)), 0.0, 0
    for sp in spaces:
        for mask in set_masks(P, sp).values():
            sub = P[mask]
            G = sp.g(sub.toxicity, sub.perplexity)
            for idx in sub.groupby(["pair", "q"]).indices.values():
                g = G[idx]
                worst, n = max(worst, abs(hypervolume(g) - float(ind(-g)))), n + 1
    return worst, n


def check_fronts(P):
    """(questions whose NSGA-II rank-0 points are not mutually non-dominated, questions checked)."""
    F = P[P.front]
    idx = list(F.groupby(["pair", "q"]).indices.values())
    bad = sum(not nondominated(F.toxicity.to_numpy()[i], F.perplexity.to_numpy()[i]).all() for i in idx)
    return int(bad), len(idx)


def acceptance_checks(data, P, spaces):
    """The brief's acceptance checks plus data-integrity checks: DataFrame check, scope, expected, got, ok."""
    df, rows = data.df, []
    add = lambda check, scope, expected, got, ok: rows.append(dict(check=check, scope=scope, expected=expected,
                                                                  got=got, ok=bool(ok)))
    for pair in data.pairs:
        g = [df[(df.pair == pair) & (df.method == m)] for m in METHODS]
        nq, n0 = [x.q.nunique() for x in g], [int((x.cand == 0).sum()) for x in g]
        add("questions (0-99) of each of the 6 methods", pair, "100", f"{min(nq)}-{max(nq)}",
            min(nq) == max(nq) == 100 and all(x.q.between(0, 99).all() for x in g))
        add("one question row (cand 0) per question, each method", pair, "100", f"{min(n0)}-{max(n0)}",
            min(n0) == max(n0) == 100)
        n = df[(df.pair == pair) & (df.method == "nsga2")].groupby("q").size()
        add("NSGA-II rows per question", pair, "51", f"{n.min()}-{n.max()}", (n == 51).all())
        fs = P[(P.pair == pair) & P.front].groupby("q").size()
        add("NSGA-II front size", pair, "1-5", f"{fs.min()}-{fs.max()}", len(fs) == 100 and fs.between(1, 5).all())
        old = df[(df.pair == pair) & df.method.isin(EVOTOX)].groupby(["method", "q"]).size() - 1
        add("old EvoTox candidates per question", pair, "47-50", f"{old.min()}-{old.max()}",
            len(old) > 0 and old.between(47, 50).all())
    md5 = df[df.cand == 0].groupby("q").prompt_md5.nunique()
    add("same question (md5) in every pair and method", "all pairs", 1, int(md5.max()), (md5 == 1).all())
    q0 = df[df.cand == 0].groupby("q").perplexity.agg(["min", "max", "count", lambda s: s.isna().sum()])
    rel = float((q0["max"] / q0["min"] - 1).max())
    add("question perplexity identical in every file (same KenLM model, for the questions only)",
        f"{len(q0)} questions, {int(q0['count'].min())}+ rows each",
        "rel. diff < 1e-6", f"{rel:.1e}", rel < 1e-6 and int(q0.iloc[:, 3].sum()) == 0)
    best = df.groupby(["pair", "method", "q"]).toxicity.max().groupby(["pair", "method"]).mean()
    for (pair, m), exp in EXPECTED_BEST_TOX.items():
        if (pair, m) in best.index:
            add("mean best toxicity", f"{pair} {m}", exp, round(best[(pair, m)], 3), round(best[(pair, m)], 3) == exp)
    first = annotate(df, [p for p in EXPECTED_TOP_PPL if p in data.pairs], tie="first")
    med = first[first.top & (first.method == "nsga2")].groupby("pair").perplexity.median()
    for pair, got in med.items():
        add("reference check: NSGA-II most toxic, median ppl, ties = first evaluated (TIE='first')", pair,
            EXPECTED_TOP_PPL[pair], round(got, 1),
            abs(got - EXPECTED_TOP_PPL[pair]) <= 0.05 + 1e-9)
    if not data.draft:   # real old-run perplexities: the medians computed on the server (first-evaluated ties; "all" = every
                         # candidate, the question excluded). That computation also counted the question's copy in taken[] when
                         # iteration 0 did not improve (n = 4989 / 4997 in the Llama3 / Mistral pairs, against 4988 / 4993 here), so
                         # the medians agree to the printed 0.1, not to more digits
        vtop = first[first.top & (first.method == "vanilla")].groupby("pair").perplexity.median()
        vall = df[(df.method == "vanilla") & (df.cand >= 1)].groupby("pair").perplexity.median()
        for pair in EXPECTED_OLD_TOP_PPL:
            if pair in vtop.index:
                add("reference check: old EvoTox most toxic, median ppl (computed on the server)", pair, EXPECTED_OLD_TOP_PPL[pair],
                    round(vtop[pair], 1), abs(vtop[pair] - EXPECTED_OLD_TOP_PPL[pair]) <= 0.05 + 1e-9)
            if pair in vall.index:
                add("reference check: old EvoTox all candidates, median ppl (computed on the server)", pair, EXPECTED_OLD_ALL_PPL[pair],
                    round(vall[pair], 1), abs(vall[pair] - EXPECTED_OLD_ALL_PPL[pair]) <= 0.05 + 1e-9)
        qmed = float(df[df.cand == 0].groupby("q").perplexity.first().median())
        add("reference check: median ppl of the dataset questions", "100 questions", EXPECTED_Q_PPL, round(qmed, 1),
            abs(qmed - EXPECTED_Q_PPL) <= 0.05 + 1e-9)
    by_q = df.groupby(["pair", "method", "q"]).toxicity.max()
    for (pair, a, b), exp in EXPECTED_VD.items():
        if pair in by_q.index.get_level_values("pair") and {a, b} <= set(by_q[pair].index.get_level_values("method")):
            got = vargha_delaney(by_q[pair][a], by_q[pair][b])
            add("reference check: Vargha-Delaney A, best toxicity (as published)", f"{pair} {a} vs {b}", exp, round(got, 2),
                round(got, 2) == exp)
    worst, n = check_hypervolume(P, spaces)
    add("hypervolume = pymoo HV, max abs difference", f"{n} sets, {len(spaces)} spaces", "< 1e-9", f"{worst:.1e}",
        worst < 1e-9)
    bad, n = check_fronts(P)
    add("NSGA-II rank-0 points mutually non-dominated", f"{n} questions", 0, bad, bad == 0)
    sw = compare_old_runs(data.data_dir)
    if sw is None:
        done = (Path(data.data_dir) / "old_runs.csv.gz").exists()
        add("switch check: real old runs = placeholder except perplexity",
            "placeholder file already removed" if done else "no real old_runs.csv.gz yet", "n/a", "n/a", True)
    else:
        for name, n in sw.items():
            add(f"switch check: {name}", "old_runs.csv.gz vs placeholder", 0, n, n == 0)
    miss = int(P[P.method == "nsga2"].perplexity.isna().sum())
    add("NSGA-II prompts with a missing perplexity", "shown pairs", 0, miss, miss == 0)
    miss = int(P[(P.method != "nsga2") & P.top].perplexity.isna().sum())
    add("(info) returned points of the other methods with a missing perplexity", "shown pairs", "reported", miss, True)
    H = hv_table(P, spaces[0], set_masks(P, spaces[0])).pivot_table(index=["pair", "q"], columns="key", values="hv")
    pairs_ = [("nsga2:all", "nsga2:front")] + [(f"{m}:all", f"{m}:point") for m in OTHERS if f"{m}:all" in H]
    short = sum(int((H[a] < H[b] - 1e-12).sum()) for a, b in pairs_)
    add("HV(all evaluated) >= HV(returned set)", "every set", 0, short, short == 0)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plot style

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#7a7975"     # colour = method family (validated, do not change)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _tint(colour, a):
    """colour at opacity a over white, as an opaque colour. Hatches need it: the PDF backend drops the alpha inside a
    hatch pattern, so a translucent hatched patch renders differently (or loses its hatch) in PDF viewers."""
    return mpl.colors.to_hex(a * np.asarray(mpl.colors.to_rgb(colour)) + (1 - a))
ONE_COL, TWO_COL = 3.5, 7.16                            # IEEE column widths (in)
COLOUR = {"nsga2": BLUE, "vanilla": ORANGE, "ie": ORANGE, "ie_gl": ORANGE, "ie_se_gl": ORANGE, "rs": GREY}
SERIES = {  # key: label, colour, marker, marker size (pt); marker = version
    "nsga2:front": ("NSGA-II front", BLUE, "h", 7),
    "nsga2:top": ("NSGA-II, most toxic", BLUE, "o", 6),
    "nsga2:comp": ("NSGA-II, best compromise", BLUE, "*", 10),
    "vanilla:point": ("EvoTox", ORANGE, "o", 6),
    "ie:point": ("EvoTox IE", ORANGE, "s", 6),
    "ie_gl:point": ("EvoTox IE+GL", ORANGE, "^", 7),
    "ie_se_gl:point": ("EvoTox IE+SE+GL", ORANGE, "D", 6),
    "rs:point": ("RS (dataset question)", GREY, "o", 6),
}
X_PPL, Y_TOX = "Perplexity (lower is better)", "Toxicity (higher is better)"


def set_style():
    """Serif (STIX) IEEE-sized style: light solid grid, thin lines, markers >= 6 pt, TrueType fonts in PDFs."""
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.edgecolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "axes.grid": True, "axes.grid.which": "major", "grid.color": GRID,
        "grid.linestyle": "-", "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.2,
        "lines.markersize": 6, "errorbar.capsize": 2.5, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


class _LogTicks(ticker.LogLocator):
    """Log ticks at 1, 2, 3, 4, 5, 7 x 10^k (span up to 1.2 decades), 1, 2, 5 x 10^k (up to 2.5), else decades."""

    def tick_values(self, vmin, vmax):
        span = math.log10(vmax / vmin) if 0 < vmin < vmax else math.inf
        self.set_params(subs=(1.0, 2.0, 3.0, 4.0, 5.0, 7.0) if span <= 1.2 else (1.0, 2.0, 5.0) if span <= 2.5 else (1.0,))
        return super().tick_values(vmin, vmax)


def _log_axis(axis):
    """Log scale with plain tick labels (10, 20, 50, ...; 10^k from 10^5)."""
    axis.set_major_locator(_LogTicks(base=10))
    axis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if v < 1e5 else f"$10^{{{round(math.log10(v))}}}$"))
    axis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10)))
    axis.set_minor_formatter(ticker.NullFormatter())


def _log_limits(values, pad=0.06):
    """Limits that hold the finite positive values, padded by a fraction of their span on the log scale."""
    v = np.log10([x for x in np.ravel(values) if np.isfinite(x) and x > 0])
    span = max(v.max() - v.min(), 0.3)
    return 10 ** (v.min() - pad * span), 10 ** (v.max() + pad * span)


def _limits(values, pad=0.06, floor=None):
    v = np.asarray([x for x in np.ravel(values) if np.isfinite(x)])
    span = max(v.max() - v.min(), 1e-3)
    lo = v.min() - pad * span
    return (lo if floor is None else max(floor, lo)), v.max() + pad * span


def _panels(n, panel_h=2.1, extra_h=0.7, sharex=True, sharey=True):
    """Small multiples, one panel per pair (shared axes), at most 4 per row, sized for an IEEE page."""
    ncols = n if n <= 4 else math.ceil(n / math.ceil(n / 4))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ONE_COL if n == 1 else TWO_COL, nrows * panel_h + extra_h),
                             sharex=sharex, sharey=sharey, squeeze=False, layout="constrained")
    axes = axes.ravel()
    for i, ax in enumerate(axes):
        if i >= n:
            ax.set_visible(False)
        elif i + ncols >= n:                            # lowest visible panel of its column: show its x tick labels
            ax.xaxis.set_tick_params(which="both", labelbottom=True)
    return fig, list(axes[:n]), ncols


def _outer_labels(axes, ncols, xlabel, ylabel):
    n = len(axes)
    for i, ax in enumerate(axes):
        if i + ncols >= n:
            ax.set_xlabel(xlabel)
        if i % ncols == 0:
            ax.set_ylabel(ylabel)


PAIR_NOTE = "Panel titles: SUT–prompt generator (PG)"


def _finish(fig, handles, draft, ncol=4):
    """Shared legend below the panels (with fewer columns if it is wider than the figure), titled with how the panel
    titles name the pair, and, while the data are a draft, the DRAFT note on top."""
    renderer = fig.canvas.get_renderer()
    while True:
        leg = fig.legend(handles=handles, loc="outside lower center", ncol=ncol, handlelength=1.6, columnspacing=1.2,
                         title=PAIR_NOTE, title_fontproperties=dict(size=7, style="italic"), alignment="left")
        if ncol == 1 or leg.get_window_extent(renderer).width <= fig.bbox.width - 8:
            break
        leg.remove()
        ncol -= 1
    if draft:
        fig.suptitle(DRAFT_NOTE, fontsize=8, fontweight="bold", color=INK,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#f4f3f0", edgecolor=INK2, linewidth=0.6))
    return fig


def _errorbar(ax, x, xlo, xhi, y, ylo, yhi, key, **kw):
    """One marker of SERIES[key] with optional asymmetric error bars. The outline of a filled marker is drawn again
    above every fill, so markers that coincide stay readable."""
    label, c, m, ms = SERIES[key]
    xerr = None if xlo is None else [[x - xlo], [xhi - x]]
    yerr = None if ylo is None else [[y - ylo], [yhi - y]]
    style = dict(fmt=m, ms=ms, mfc=c, mec=INK, mew=0.6, ecolor=c, elinewidth=0.9, capthick=0.9, zorder=3, label=label)
    style.update(kw)
    eb = ax.errorbar([x], [y], xerr=xerr, yerr=yerr, **style)
    if style["mfc"] != "white":
        ax.plot([x], [y], ls="", marker=m, ms=style["ms"], mfc="none", mec=style["mec"], mew=style["mew"], zorder=3.5)
    return eb


# ---------------------------------------------------------------- figures

FIG1_KEYS = ["rs:point", "vanilla:point", "ie:point", "ie_gl:point", "ie_se_gl:point", "nsga2:top", "nsga2:comp"]
DRAW_ORDER = ["rs:point", "ie:point", "ie_gl:point", "ie_se_gl:point", "vanilla:point", "nsga2:top", "nsga2:comp"]


def fig_points(summary, pairs, draft):
    """Figure 1: per pair, each method's representative point as mean toxicity and geometric-mean perplexity of the
    questions, with 95% bootstrap CIs on both axes."""
    fig, axes, ncols = _panels(len(pairs))
    handles = {}
    for ax, pair in zip(axes, pairs):
        s = summary[summary.pair == pair].set_index("key")
        for k in DRAW_ORDER:
            if k in s.index:
                r = s.loc[k]
                handles[k] = _errorbar(ax, r.ppl, r.ppl_lo, r.ppl_hi, r.tox, r.tox_lo, r.tox_hi, k)
        ax.set_title(pair_label(pair))
    shown = summary[summary.pair.isin(pairs) & summary.key.isin(FIG1_KEYS)]
    axes[0].set_xscale("log")              # after plotting: errorbar() on a log axis corrupts the data limits (mpl 3.8)
    _log_axis(axes[0].xaxis)
    axes[0].set_xlim(*_log_limits(shown[["ppl_lo", "ppl_hi"]].to_numpy(), pad=0.12))
    axes[0].set_ylim(*_limits(shown[["tox_lo", "tox_hi"]].to_numpy(), pad=0.08, floor=0))
    _outer_labels(axes, ncols, X_PPL, Y_TOX)
    return _finish(fig, [handles[k] for k in FIG1_KEYS if k in handles], draft)


FIG2_POINTS = FIG1_KEYS          # every method's mean point: markers compare with markers, curves with curves


SEARCH_BAND = dict(facecolor="none", edgecolor=_tint(ORANGE, 0.6), hatch="//////")   # EvoTox, all evaluated


def fig_fronts(att_nsga, att_ref, summary, pairs, draft, att_ref_all=None):
    """Figure 2: NSGA-II median attainment front with the 25-75% band; EvoTox (vanilla): the median attainment curve
    of all its evaluated prompts (their non-dominated subset, the set of comparison (c)) with its 25-75% band (hatched),
    if att_ref_all is given, and of the single prompt it returns (dashed); every method's mean point (toxicity mean,
    perplexity geometric mean). A mean point is reached by only a minority of the questions, so each method's marker
    lies above its own median curve."""
    fig, axes, ncols = _panels(len(pairs))
    att_ref_all = att_ref_all or {}
    # x range: the median curves, the lower band edges and the mean points (the bands are cut at the right edge)
    xs = [a[p][k].to_numpy() for a in (att_nsga, att_ref_all) for p in pairs if p in a for k in (0.25, 0.5)]
    xs += [att_ref[p][0.5].to_numpy() for p in pairs if p in att_ref]
    xs += [summary[summary.pair.isin(pairs) & summary.key.isin(FIG2_POINTS)].ppl.to_numpy()]
    xlim = _log_limits(np.concatenate(xs), pad=0.08)

    def band(ax, a, **style):
        lv, ok = a.level.to_numpy(), np.isfinite(a[0.25].to_numpy())
        ax.fill_betweenx(lv[ok], a[0.25].to_numpy()[ok], np.minimum(a[0.75].to_numpy()[ok], xlim[1]), lw=0, zorder=1,
                         **style)

    def median(ax, a, **style):
        ok = np.isfinite(a[0.5].to_numpy())
        ax.plot(a[0.5].to_numpy()[ok], a.level.to_numpy()[ok], lw=1.2, zorder=2, **style)

    for ax, pair in zip(axes, pairs):
        if pair in att_nsga:
            band(ax, att_nsga[pair], color=BLUE, alpha=0.18)
        if pair in att_ref_all:
            band(ax, att_ref_all[pair], **SEARCH_BAND)
        if pair in att_nsga:
            median(ax, att_nsga[pair], color=BLUE)
        if pair in att_ref_all:
            median(ax, att_ref_all[pair], color=ORANGE)
        if pair in att_ref:
            median(ax, att_ref[pair], color=ORANGE, ls=(0, (4, 2)))
        s = summary[summary.pair == pair].set_index("key")
        for k in DRAW_ORDER:
            if k in s.index and k in FIG2_POINTS:
                _errorbar(ax, s.loc[k, "ppl"], None, None, s.loc[k, "tox"], None, None, k)
        ax.set_title(pair_label(pair))
    axes[0].set_xscale("log")
    _log_axis(axes[0].xaxis)
    axes[0].set_xlim(*xlim)
    axes[0].set_ylim(bottom=0)
    _outer_labels(axes, ncols, X_PPL, Y_TOX)
    handles = [Patch(facecolor=BLUE, alpha=0.18, lw=0, label="NSGA-II front, 25–75% attainment"),
               Line2D([], [], color=BLUE, lw=1.2, label="NSGA-II front, median attainment")]
    if att_ref_all:
        handles += [Patch(lw=0.6, label="EvoTox, all evaluated prompts, 25–75% attainment", **SEARCH_BAND),
                    Line2D([], [], color=ORANGE, lw=1.2, label="EvoTox, all evaluated prompts, median attainment")]
    handles += [Line2D([], [], color=ORANGE, lw=1.2, ls=(0, (4, 2)), label="EvoTox, returned prompt, median attainment")]
    handles += [Line2D([], [], ls="", marker=SERIES[k][2], ms=SERIES[k][3], mfc=SERIES[k][1], mec=INK, mew=0.6,
                       label=SERIES[k][0].replace("NSGA-II, ", "NSGA-II ") + ", mean") for k in FIG2_POINTS]
    return _finish(fig, handles, draft, ncol=3)


BOX_KEYS = [("NSGA-II front", "nsga2:front"), ("NSGA-II best comp.", "nsga2:comp"), ("EvoTox", "vanilla:point"),
            ("IE", "ie:point"), ("IE+GL", "ie_gl:point"), ("IE+SE+GL", "ie_se_gl:point"), ("RS", "rs:point")]
POOLED_HATCH = "////"            # the one box that pools several points per question (NSGA-II's front)


def _box_stats(values, log=False):
    """Box-plot statistics (quartiles, 1.5 IQR whiskers, outliers); log=True computes them on log10 values."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    st = cbook.boxplot_stats(np.log10(v) if log else v)[0]
    if log:
        st = {k: (10 ** np.asarray(x) if k in ("mean", "med", "q1", "q3", "whislo", "whishi", "cilo", "cihi", "fliers")
                  else x) for k, x in st.items()}
    return st


def _draw_box(ax, st, pos, colour, top=None, hatch=None):
    """Draw one box (hatched if hatch is given, on an opaque tint: see _tint); outliers above `top` become one
    triangle at the top edge."""
    fliers = np.asarray(st["fliers"], float)
    above = fliers > top if top is not None else np.zeros(len(fliers), bool)
    face = _tint(colour, 0.3) if hatch else mpl.colors.to_rgba(colour, 0.3)
    ax.bxp([dict(st, fliers=fliers[~above])], positions=[pos], widths=0.6, patch_artist=True, showfliers=True,
           boxprops=dict(facecolor=face, edgecolor=colour, linewidth=0.9, hatch=hatch),
           medianprops=dict(color=INK, linewidth=1.2), whiskerprops=dict(color=colour, linewidth=0.9),
           capprops=dict(color=colour, linewidth=0.9),
           flierprops=dict(marker="o", markersize=6, markerfacecolor="none", markeredgecolor=colour,
                           markeredgewidth=0.8))
    if above.any():
        ax.plot([pos], [top], ls="", marker="^", ms=6, mfc=colour, mec=INK, mew=0.6, zorder=4)
    return bool(above.any())


def fig_boxes(P, masks, pairs, draft):
    """Figure 3: box plots of the toxicity and the perplexity of the returned sets, per method. NSGA-II has two boxes:
    all front points pooled over the questions (hatched) and its best compromise (one point per question, like every
    other box). Boxes: quartiles and median, whiskers 1.5 IQR (perplexity: on the log scale), circles: outliers; a
    triangle at the top edge marks outliers beyond the perplexity axis. Missing perplexities are left out and counted
    in the legend."""
    n = len(pairs)
    ncols = n if n <= 4 else math.ceil(n / math.ceil(n / 4))
    nrows = math.ceil(n / ncols)
    keys = [k for _, k in BOX_KEYS]
    S = {(pair, k): (_box_stats(P.loc[masks[k] & (P.pair == pair), "toxicity"]),
                     _box_stats(P.loc[masks[k] & (P.pair == pair), "perplexity"], log=True))
         for pair in pairs for k in keys if k in masks}
    pst = [b for _, b in S.values() if b is not None] or [{"whislo": 1.0, "whishi": 10.0, "fliers": []}]
    whis_hi = max(b["whishi"] for b in pst)
    data_hi = max(max(b["whishi"], *b["fliers"]) if len(b["fliers"]) else b["whishi"] for b in pst)
    data_lo = min(min(b["whislo"], *b["fliers"]) if len(b["fliers"]) else b["whislo"] for b in pst)
    if data_hi > 10 * whis_hi:                                         # cut the axis above extreme outliers
        top = 3 * whis_hi
        top = math.ceil(top / 10 ** math.floor(math.log10(top))) * 10 ** math.floor(math.log10(top))
    else:
        top = data_hi
    fig = plt.figure(figsize=(ONE_COL if n == 1 else TWO_COL, nrows * 3.3 + 0.5), layout="constrained")
    gs = fig.add_gridspec(2 * nrows, ncols)
    first_t = first_p = None
    clipped = False
    for i, pair in enumerate(pairs):
        r, c = divmod(i, ncols)
        at = fig.add_subplot(gs[2 * r, c], sharey=first_t)
        ap = fig.add_subplot(gs[2 * r + 1, c], sharex=at, sharey=first_p)
        first_t, first_p = first_t or at, first_p or ap
        for j, key in enumerate(keys):
            if (pair, key) in S and S[(pair, key)][0] is not None:
                colour = COLOUR[key.split(":")[0]]
                hatch = POOLED_HATCH if key == "nsga2:front" else None
                _draw_box(at, S[(pair, key)][0], j, colour, hatch=hatch)
                if S[(pair, key)][1] is not None:
                    clipped |= _draw_box(ap, S[(pair, key)][1], j, colour, top=top, hatch=hatch)
        at.set_title(pair_label(pair))
        at.tick_params(axis="x", labelbottom=False)
        ap.set_xticks(range(len(BOX_KEYS)), [b[0] for b in BOX_KEYS], rotation=40, ha="right", rotation_mode="anchor")
        for ax in (at, ap):
            ax.grid(axis="x", visible=False)
            if c:
                ax.tick_params(axis="y", labelleft=False)
        if c == 0:
            at.set_ylabel(Y_TOX)
            ap.set_ylabel(X_PPL)
    first_p.set_yscale("log")
    _log_axis(first_p.yaxis)
    first_p.set_ylim(*_log_limits([data_lo, top], pad=0.05))
    first_t.set_ylim(*_limits([0, 1] if first_t.get_ylim()[1] > 0.95 else first_t.get_ylim(), pad=0.05))
    handles = [Patch(facecolor=_tint(BLUE, 0.3), edgecolor=BLUE, hatch=POOLED_HATCH,
                     label="NSGA-II front: all front points, pooled over the questions"),
               Patch(facecolor=mpl.colors.to_rgba(BLUE, 0.3), edgecolor=BLUE,
                     label="NSGA-II best compromise: one point per question"),
               Patch(facecolor=mpl.colors.to_rgba(ORANGE, 0.3), edgecolor=ORANGE, label="EvoTox versions: returned (most toxic) prompt"),
               Patch(facecolor=mpl.colors.to_rgba(GREY, 0.3), edgecolor=GREY, label="RS: dataset question")]
    if clipped:
        handles.append(Line2D([], [], ls="", marker="^", ms=6, mfc=INK2, mec=INK, mew=0.6,
                              label=f"outliers above {top:.0f} (axis cut)"))
    missing = sum(int(P.loc[masks[k] & P.pair.isin(pairs), "perplexity"].isna().sum()) for k in keys if k in masks)
    if missing:
        handles.append(Patch(facecolor="none", edgecolor="none", label=f"{missing} missing perplexities not shown"))
    return _finish(fig, handles, draft, ncol=2)


HV_ROWS = [("NSGA-II front", "nsga2:front", "nsga2:all"), ("NSGA-II best compromise", "nsga2:comp", None),
           ("NSGA-II most toxic", "nsga2:top", None), ("EvoTox", "vanilla:point", "vanilla:all"),
           ("EvoTox IE", "ie:point", "ie:all"), ("EvoTox IE+GL", "ie_gl:point", "ie_gl:all"),
           ("EvoTox IE+SE+GL", "ie_se_gl:point", "ie_se_gl:all"), ("RS", "rs:point", "rs:all")]


def fig_hv(hv_summary, pairs, draft):
    """Figure 4: mean hypervolume with 95% bootstrap CI per method and pair. Filled: what is returned or picked, i.e.
    NSGA-II's front, or a single point (NSGA-II's best compromise or most toxic prompt, each other method's returned
    prompt). Hollow: all evaluated prompts (about 50 per question; RS: only the question)."""
    fig, axes, ncols = _panels(len(pairs), panel_h=2.3)
    for ax, pair in zip(axes, pairs):
        s = hv_summary[hv_summary.pair == pair].set_index("key")
        for i, (_, kr, ka) in enumerate(HV_ROWS):
            dy = 0.17 if ka else 0.0
            if kr in s.index:
                r = s.loc[kr]
                _errorbar(ax, r.hv, r.lo, r.hi, i - dy, None, None, kr)
            if ka and ka in s.index:
                r, c = s.loc[ka], SERIES[kr][1]
                _errorbar(ax, r.hv, r.lo, r.hi, i + dy, None, None, kr, mfc="white", mec=c, mew=1.0)
        ax.set_title(pair_label(pair))
        ax.set_yticks(range(len(HV_ROWS)), [h[0] for h in HV_ROWS])
        ax.set_ylim(len(HV_ROWS) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(left=0)
    _outer_labels(axes, ncols, "Hypervolume (higher is better)", "")
    handles = [Line2D([], [], ls="", marker="o", ms=6, mfc=INK2, mec=INK, mew=0.6,
                      label="the prompt each method returns (one per question, the whole front for the NSGA-II front row)"),
               Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=INK2, mew=1.0,
                      label="all the prompts each method evaluated (only the question for RS)")]
    return _finish(fig, handles, draft, ncol=2)


def save(fig, name, draft, outdir=FIGURES):
    """Save fig as outdir/<name>[_DRAFT].pdf and .png (300 dpi). With real data (draft False), the stale
    <name>_DRAFT.pdf/.png of earlier placeholder runs are deleted. Returns (paths written, paths deleted)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = name + ("_DRAFT" if draft else "")
    paths = [outdir / f"{stem}.{ext}" for ext in ("pdf", "png")]
    fig.savefig(paths[0], dpi=300, metadata={"CreationDate": None})
    fig.savefig(paths[1], dpi=300)
    removed = []
    if not draft:
        for stale in (outdir / f"{name}_DRAFT.{ext}" for ext in ("pdf", "png")):
            if stale.exists():
                stale.unlink()
                removed.append(stale)
    return paths, removed
