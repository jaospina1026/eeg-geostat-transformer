"""Functional geostatistics for EEG (variograms, functional PSD descriptor, biomarkers).

Reusable definitions extracted from the companion notebook
``notebooks/01_functional_geostatistics.ipynb``. Function and class bodies are kept verbatim; where the
notebook redefined a name while iterating, only the final version is kept.

These modules are a library of the paper's building blocks. End-to-end
execution (data loading, configuration, training) lives in the notebooks:
some functions expect configuration constants or a fitted montage that the
notebooks set up. Import what you need, or read the notebook for the full
pipeline.
"""


import sys, subprocess
import os, glob, json, re, pickle, warnings, itertools
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import sparse
from scipy.optimize import curve_fit, brentq
from scipy.spatial import ConvexHull
from scipy.signal import welch
from scipy.stats import kruskal, mannwhitneyu, spearmanr, friedmanchisquare, chi2_contingency
from scipy.integrate import cumulative_trapezoid
from scipy.special import kv as _kv, gamma as _gamma_fn
import mne
from mne.time_frequency import psd_array_multitaper
from mne.stats import permutation_cluster_test, ttest_ind_no_p, combine_adjacency
from sklearn.preprocessing import SplineTransformer
from tqdm.auto import tqdm
from joblib import Parallel, delayed
from skfda.representation.basis import BSplineBasis, FourierBasis
from skfda.misc.operators import gram_matrix, LinearDifferentialOperator
from mne.channels.layout import _find_topomap_coords
import time
from scipy.stats import f as _fdist, t as _tdist
import shutil


# --- Configuration constants (from the notebook) ---
BASE_DIR = os.environ.get("CAUEEG_BASE_DIR",
                          "/content/drive/MyDrive/Carpeta_Doctorado/data_completa/caueeg-dataset")
EDF_DIR = os.path.join(BASE_DIR, "signal", "edf")
EVENT_DIR = os.path.join(BASE_DIR, "event")
DEMENTIA_JSON = os.path.join(BASE_DIR, "dementia-no-overlap.json")
OUT_DIR = os.environ.get("FDA_OUT_DIR", os.path.join(BASE_DIR, "results_v23"))
SUBJ_CACHE_DIR = os.path.join(BASE_DIR, "cache_v23_subjects")   # one pickle per subject (resumable)
EYES_CLOSED_KEYWORDS = ["eyes closed", "eye closed"]
EYES_OPEN_KEYWORDS = ["eyes open", "eye open"]
WIN_SEC = 4.0             # epoch length (s)
MIN_EC_SEC = 60.0         # >= 1 min of eyes-closed signal before preprocessing
N_EPOCHS_EQUAL = int(round(MIN_EC_SEC / WIN_SEC))   # 15 epochs (60 s) per subject after preprocessing
TARGET_SFREQ = 128.0
ICA_FIT_HIGH_FREQ = 99.0                      # ICLabel was trained on 1-100 Hz data
ICA_METHOD = "picard"
ICA_FIT_PARAMS = dict(ortho=False, extended=True)   # Picard settings equivalent to extended Infomax
ICA_RANDOM_STATE = 97
ICLABEL_KEEP = ("brain",)                     # components kept; everything else is removed
AR_N_INTERPOLATE = np.array([1, 2, 4])        # autoreject (local) grid, 19-channel montage
AR_CONSENSUS = np.linspace(0.1, 1.0, 10)
AR_CV = 5
AR_RANDOM_STATE = 42
PSD_BANDWIDTH = 1.0         # full bandwidth (Hz): +/-0.5 Hz smoothing, NW = T*B/2 = 2, ~3 tapers
PSD_BANDWIDTH_SENS = 2.0    # former MNE default (8/T) -> sensitivity analysis
SCOREPOCHS_NPERSEG_SEC = 2.0   # Welch window used only to score epochs (Fraschini et al., 2022)
LAMBDA_GRID = np.logspace(-6, 6, 41)
N_BOOT = int(os.environ.get("FDA_N_BOOT", "500"))
N_PERM = int(os.environ.get("FDA_N_PERM", "5000"))   # permutations for 2-D (subjects x channels) cluster tests
N_PERM_3D = int(os.environ.get("FDA_N_PERM_3D", "1000"))   # permutations for 3-D (subjects x frequency x channels) tests
ALPHA = 0.05
SEED = 20261024
GROUP_NAMES = {0: "Normal", 1: "MCI", 2: "Dementia"}
GROUP_COLORS = {0: "#2a9d8f", 1: "#e9a03b", 2: "#c8553d"}
CANONICAL = ['Fp1','Fp2','F7','F3','FZ','F4','F8','T3','C3','CZ','C4','T4','T5','P3','PZ','P4','T6','O1','O2']
DISPLAY = {c: c.replace("FZ", "Fz").replace("CZ", "Cz").replace("PZ", "Pz") for c in CANONICAL}
CH_LABELS = [DISPLAY[c] for c in CANONICAL]
N_CH = len(CANONICAL)
LEGACY_TO_MODERN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
SPHERE_ROI = SPHERE_ROI or (0.0, 0.0, 0.0, SPHERE_SCALE["ROI"] * _rmax)
SPHERE_TOPO = SPHERE_TOPO or (0.0, 0.0, 0.0, SPHERE_SCALE["TOPO"] * _rmax)
SPHERE_ADJ = SPHERE_ADJ or (0.0, 0.0, 0.0, SPHERE_SCALE["ADJ"] * _rmax)
SPHERE_SCALE = {"ROI": 1.10, "TOPO": 1.05, "ADJ": 1.10}
N_JOBS = int(os.environ.get("FDA_N_JOBS", os.cpu_count() or 1))
N_SUBJECTS_MAX = int(os.environ.get("FDA_N_SUBJECTS_MAX", "0")) or None   # quick tests only
MACROS = {}
PRETTY = {"eps2": r"$\varepsilon^2$", "rho": r"$\rho$", "H": r"$H$", "p": r"$p$", "q": r"$q$",
          "q_NM": r"$q_{\mathrm{NM}}$", "q_MD": r"$q_{\mathrm{MD}}$", "q_ND": r"$q_{\mathrm{ND}}$",
          "delta_ND": r"$\delta_{\mathrm{ND}}$", "p_NA": r"$p_{\mathrm{NA}}$", "delta_NA": r"$\delta_{\mathrm{NA}}$",
          "delta": r"$\delta$", "h95": r"$h_{95}$", "hmax": r"$h_{\max}$", "r2": r"$R^2$", "rmse": "RMSE",
          "aicc": "AICc", "akaike_w": r"Akaike $w$", "on_bound": "bound hit", "a": r"$a$",
          "n_sig_F": r"$n$ ($F$)", "min_p_F": r"$p$ ($F$)", "chans_F": r"electrodes ($F$)",
          "n_sig_t": r"$n$ ($t$)", "min_p_t": r"$p$ ($t$)", "chans_t": r"electrodes ($t$)",
          "p_KW": r"$p_{\mathrm{KW}}$", "q_KW": r"$q_{\mathrm{KW}}$", "p_MW": r"$p_{\mathrm{MW}}$", "q_MW": r"$q_{\mathrm{MW}}$",
          "chi2": r"$\chi^2$", "f_lo": "from (Hz)", "f_hi": "to (Hz)", "n_features": "size"}
XYZ = np.vstack([_pos["ch_pos"][ch] for ch in _mod_names])          # metres, head coordinates
UNIT = _vec / np.linalg.norm(_vec, axis=1, keepdims=True)
CENTRAL_ANGLE = np.arccos(np.clip(UNIT @ UNIT.T, -1.0, 1.0))
DIST_GC = 100.0 * HEAD_RADIUS_M * CENTRAL_ANGLE                     # great-circle distance (cm): PRIMARY
DIST_CHORD = 100.0 * np.linalg.norm(XYZ[:, None] - XYZ[None], axis=-1)   # 3-D chord (cm): sensitivity
DIST_2D = np.linalg.norm(_xy2d[:, None] - _xy2d[None], axis=-1)
DISTANCES = {"great-circle (cm)": DIST_GC, "3-D chord (cm)": DIST_CHORD, "2-D topomap (a.u.)": DIST_2D}
IU = np.triu_indices(N_CH, 1)
_A = np.c_[2 * _xy[_ring], np.ones(len(_ring))]
POS2D = _xy - np.array([_cx, _cy])
INFO = mne.create_info(CH_LABELS, sfreq=TARGET_SFREQ, ch_types="eeg")
ADJ_DELAUNAY = spherical_delaunay_adjacency(UNIT)
MIRROR = {"Fp1": "Fp2", "F7": "F8", "F3": "F4", "T3": "T4", "C3": "C4", "T5": "T6", "P3": "P4", "O1": "O2"}
ADJ = ADJ_DELAUNAY | ADJ_DELAUNAY[np.ix_(_mi, _mi)]
ADJ_SPARSE = sparse.csr_matrix(ADJ.astype(int))
EDGES = np.array([(i, j) for i, j in zip(*IU) if ADJ[i, j]])
EDGE_LEN = DIST_GC[EDGES[:, 0], EDGES[:, 1]]
REGIONS3 = {"Anterior": ['Fp1','Fp2','F7','F3','Fz','F4','F8'],
            "Central": ['T3','C3','Cz','C4','T4'],
            "Posterior": ['T5','P3','Pz','P4','T6','O1','O2']}
REGION3_IDX = {r: [CH_LABELS.index(c) for c in chs] for r, chs in REGIONS3.items()}
REGION_COLORS = {"Anterior": "#4C72B0", "Central": "#DD8452", "Posterior": "#55A868"}
ROWS = load_annotations(DEMENTIA_JSON)[:N_SUBJECTS_MAX]
RESULTS = Parallel(n_jobs=N_JOBS, verbose=0)(delayed(_cached)(r) for r in tqdm(ROWS, desc="subjects"))
META = pd.DataFrame([{k: v for k, v in r.items() if k not in ("psd", "psd_bw2", "psd_all_epochs", "freqs", "ic_labels")}
                     for r in RESULTS])
INC = [r for r in RESULTS if r["status"] == "included" and r["label"] in (0, 1, 2)]
FREQS = INC[0]["freqs"]; GRID = np.asarray(FREQS); T = len(GRID)
FREQS = INC[0]["freqs"]; GRID = np.asarray(FREQS); T = len(GRID)
FREQS = INC[0]["freqs"]; GRID = np.asarray(FREQS); T = len(GRID)
SUBJECTS = {g: [r["psd"] for r in INC if r["label"] == g] for g in (0, 1, 2)}
SUBJECTS_BW2 = {g: [r["psd_bw2"] for r in INC if r["label"] == g] for g in (0, 1, 2)}
SUBJECTS_ALLEP = {g: [r["psd_all_epochs"] for r in INC if r["label"] == g] for g in (0, 1, 2)}
AGES = {g: np.array([float(r["age"]) if r["age"] is not None else np.nan for r in INC if r["label"] == g]) for g in (0, 1, 2)}
SERIALS = {g: [r["serial"] for r in INC if r["label"] == g] for g in (0, 1, 2)}
IC_REMOVED = {g: np.array([r["n_ic_removed"] for r in INC if r["label"] == g]) for g in (0, 1, 2)}
PAIRS = [(0, 1), (1, 2), (0, 2)]
TAB_SAMPLE = save_table(pd.DataFrame(rows), "T1_sample_characteristics")
CANDIDATES = {"B-spline": BSplineBasis(domain_range=(GRID[0], GRID[-1]), n_basis=N_BASIS_RICH, order=BSPLINE_ORDER),
              "Fourier": FourierBasis(domain_range=(GRID[0], GRID[-1]), n_basis=N_BASIS_RICH + 1)}
GCV_RES = {}
BASIS_TYPE = min(GCV_RES, key=lambda k: GCV_RES[k]["gcv"])
W = np.asarray(BASIS.gram_matrix())
_SMOOTHER = np.linalg.solve(PHI.T @ PHI + LAMBDA_STAR * PEN, PHI.T)        # [n_basis, n_freq]
COEFS = {g: [fit_penalized(s) for s in SUBJECTS[g]] for g in (0, 1, 2)}
COEFS_BW2 = {g: [fit_penalized(s) for s in SUBJECTS_BW2[g]] for g in (0, 1, 2)}
COEFS_ALLEP = {g: [fit_penalized(s) for s in SUBJECTS_ALLEP[g]] for g in (0, 1, 2)}
ALL_AGES = np.concatenate([AGES[g] for g in (0, 1, 2)])
REFERENCE_AGE = float(np.nanmean(ALL_AGES)); macro("refAge", REFERENCE_AGE, ".1f")
COEFS_AGE = residualize_by_age(COEFS, AGES)
AGE_LO = max(np.nanpercentile(AGES[g], 5) for g in (0, 1, 2))
AGE_HI = min(np.nanpercentile(AGES[g], 95) for g in (0, 1, 2))
IN_SUPPORT = {g: (AGES[g] >= AGE_LO) & (AGES[g] <= AGE_HI) for g in (0, 1, 2)}
TRAPZ_W = np.zeros(T); TRAPZ_W[:-1] += np.diff(GRID) / 2; TRAPZ_W[1:] += np.diff(GRID) / 2
N_QUANTILE = 200; QLEVELS = (np.arange(N_QUANTILE) + 0.5) / N_QUANTILE
N_QUANTILE = 200; QLEVELS = (np.arange(N_QUANTILE) + 0.5) / N_QUANTILE
_S = np.cov(_allvec, rowvar=False); _S = 0.999 * _S + 0.001 * np.trace(_S) / len(_S) * np.eye(len(_S))
W_MAHA = np.linalg.inv(_S)
METRICS = {"L2": lambda Z: d2_l2(Z, W), "Wasserstein": d2_wasserstein,
           "Mahalanobis": lambda Z: d2_l2(Z, W_MAHA), "Fisher-Rao": d2_fisher_rao}
METRIC_UNITS = {"L2": r"(log$_{10}$ PSD)$^2$", "Wasserstein": r"Hz$^2$", "Mahalanobis": "a.u.", "Fisher-Rao": r"rad$^2$"}
VARIANTS = {"raw": COEFS, "age-adjusted": COEFS_AGE}
D2 = {(m, v): d2_stack(C, m) for m in METRICS for v, C in VARIANTS.items()}
D2_SENS = {"PSD bandwidth 2 Hz": d2_stack(COEFS_BW2, "L2"), "all clean epochs": d2_stack(COEFS_ALLEP, "L2")}
MODELS = {"exponential": exponential, "spherical": spherical, "Gaussian": gaussian,
          "Matérn (ν=1.5)": matern15, "Matérn (ν=2.5)": matern25}
A_MAX_FACTOR = 3.0      # scale parameter allowed up to 3 x the largest observed lag (then flagged)
EMP = {}
GL = pd.concat([group_level_table(m, v) for m in METRICS for v in VARIANTS], ignore_index=True)
COMMON_MODEL = (GL[(GL.metric == "L2") & (GL.variant == "raw")].groupby("model").aicc.sum().idxmin())
BOOT = {g: bootstrap_group(D2[("L2", "raw")][g], COMMON_MODEL) for g in (0, 1, 2)}
SHORT_MASK = ADJ[IU]                                           # adjacent pairs (frozen graph)
_h = DIST_GC[IU]; LONG_MASK = _h >= np.quantile(_h, 2 / 3)    # upper tertile of distances
ENDPOINT_LABELS = {"AUC": "lag-averaged semivariance (AUC)", "short": "short-lag semivariance",
                   "long": "long-lag semivariance", "ratio": "short/long ratio",
                   "sill": f"sill ({COMMON_MODEL})", "h95": f"practical range h95 ({COMMON_MODEL})"}
RES_MAIN = results_table(ENDPOINTS[("L2", "raw")], "L2, raw")
RES_AGE = results_table(ENDPOINTS[("L2", "age-adjusted")], "L2, age-adjusted")
T3 = pd.concat([RES_MAIN, RES_AGE], ignore_index=True)
N_NEIGH = ADJ.sum(1)
NSV = {(m, v): {g: neighbourhood_semivariance(D2[(m, v)][g]) for g in (0, 1, 2)} for m in METRICS for v in VARIANTS}
T_THRESH_2 = None   # filled per test from the t distribution (p < 0.05, two-sided)
CLUST = {}
T4 = save_table(pd.DataFrame(rows), "T4_sensor_cluster_tests", float_format="%.4f")
MASK_PARAMS = dict(marker="o", markerfacecolor="none", markeredgecolor="k", markersize=9, markeredgewidth=1.8)
FSTEP = max(1, int(round(0.5 / np.diff(GRID).mean())))          # 0.5-Hz resolution to save time
FIDX = np.arange(0, T, FSTEP); F3D = GRID[FIDX]
FIDX = np.arange(0, T, FSTEP); F3D = GRID[FIDX]
PSD_ADJ = {g: np.stack([(PHI @ Z.T)[FIDX] for Z in COEFS_AGE[g]]) for g in (0, 1, 2)}   # [n, f, 19]
ADJ_3D = combine_adjacency(len(F3D), ADJ_SPARSE)
_T5 = pd.DataFrame(rows)
T5 = save_table(_T5, "T5_spectral_clusters", float_format="%.3f")
SENS = [RES_MAIN[RES_MAIN.endpoint.isin([ENDPOINT_LABELS[k] for k in ("AUC", "short", "ratio", "sill")])]]
_X = np.column_stack([np.ones(N_CH), UNIT]); P_DET = np.eye(N_CH) - _X @ np.linalg.pinv(_X)
_X = np.column_stack([np.ones(N_CH), UNIT]); P_DET = np.eye(N_CH) - _X @ np.linalg.pinv(_X)
TS = pd.concat(SENS, ignore_index=True)
_SENS_TAG = {"3-D chord distance": "Chord", "2-D topomap distance": "TwoD", "PSD bandwidth 2 Hz": "Bw",
             "all clean epochs": "AllEp", "Wasserstein, raw": "Wass", "Mahalanobis, raw": "Maha",
             "Fisher-Rao, raw": "Fr", "age-adjusted, common age support": "Support",
             "linear spatial trend removed": "Detr"}
PAIRS_ND = match_by_age(AGES[0], AGES[2]); macro("nMatchedPairs", len(PAIRS_ND))
TR = pd.DataFrame(rows); TR["q"] = np.concatenate([bh_fdr(TR[TR.variant == v].p) for v in VARIANTS])
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
ANT = [CH_LABELS.index(c) for c in REGIONS3["Anterior"]]; POST = [CH_LABELS.index(c) for c in REGIONS3["Posterior"]]
ANT = [CH_LABELS.index(c) for c in REGIONS3["Anterior"]]; POST = [CH_LABELS.index(c) for c in REGIONS3["Posterior"]]
CLASS = pd.DataFrame([classical(S) for g in (0, 1, 2) for S in SUBJECTS[g]])


# --- Definitions ---

def macro(name, value, fmt=None):
    """Registers \\name -> value for results_macros.tex (letters only in LaTeX macro names)."""
    assert re.fullmatch(r"[A-Za-z]+", name), name
    MACROS[name] = (format(value, fmt) if fmt else str(value))
    return MACROS[name]


def fmt_p(p):
    """APA-like p formatting with a decimal point (AO): p < .001 written as p < 0.001."""
    if not np.isfinite(p): return "NA"
    if p < 1e-3:
        e = int(np.floor(np.log10(p))); m = p / 10**e
        return f"\\ensuremath{{{m:.2f}\\times 10^{{{e}}}}}"
    return f"{p:.3f}"


def _tex_escape(x):
    if isinstance(x, str) and not x.startswith("$"):
        return x.replace("\\", "/").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    return x


def save_table(df, name, caption=None, index=False, float_format="%.3f"):
    df.to_csv(os.path.join(TAB_DIR, f"{name}.csv"), index=index)
    t = df.copy()
    t.columns = [PRETTY.get(str(c), _tex_escape(str(c).replace("_", " "))) for c in t.columns]
    t = t.apply(lambda col: col.map({True: "yes", False: "no"}) if col.dtype == bool else col)
    t = t.apply(lambda col: col.map(_tex_escape) if col.dtype == object else col)
    with open(os.path.join(TAB_DIR, f"{name}.tex"), "w") as f:
        f.write(t.to_latex(index=index, float_format=lambda v: float_format % v if abs(v) >= 1e-3 or v == 0 else f"{v:.1e}",
                           escape=False))
    return df


def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight")


def template_montage():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return mne.channels.make_standard_montage("standard_1020")
        except Exception:
            return mne.channels.make_standard_montage("colin27_1020")


def spherical_delaunay_adjacency(unit_xyz):
    pts = np.vstack([unit_xyz, [0.0, 0.0, -1.0]])
    hull = ConvexHull(pts)
    n = len(unit_xyz); A = np.zeros((n, n), bool)
    for simplex in hull.simplices:
        for i, j in itertools.combinations(simplex, 2):
            if i < n and j < n:
                A[i, j] = A[j, i] = True
    return A


def lag_bins(D, nbins):
    h = D[IU]; edges = np.linspace(0, h.max() + 1e-9, nbins + 1)
    return edges, np.clip(np.digitize(h, edges) - 1, 0, nbins - 1)


def _sensor_xy(sphere):
    return POS2D


def blank_head(ax, sphere):
    mne.viz.plot_topomap(np.zeros(N_CH), POS2D, axes=ax, show=False, sensors=False, contours=0,
                         cmap=matplotlib.colors.ListedColormap(["white"]), vlim=(0, 1), sphere=sphere)


def read_events(path, sfreq):
    out = []
    for e in json.load(open(path)):
        if isinstance(e, (list, tuple)) and len(e) >= 2:
            out.append((float(e[0]) / sfreq, str(e[1])))
    return sorted(out, key=lambda x: x[0])


def _norm_label(lab):
    lab = lab.strip().lower()
    lab = re.sub(r"\s*-\s*[\d.]+\s*hz", "", lab)          # "photic on - 3.0 hz" -> "photic on"
    lab = re.sub(r"montage\s*\d+", "montage", lab)
    return lab


def _edf_sfreq(path):
    raw = mne.io.read_raw_edf(path, preload=False, verbose=False)
    return raw.info["sfreq"], raw.times[-1]


def audit_events(event_dir, edf_dir, max_files=None):
    files = sorted(glob.glob(os.path.join(event_dir, "*.json")))[:max_files]
    label_counter, ender_counter = Counter(), Counter()
    rows = []
    for f in tqdm(files, desc="event audit"):
        serial = os.path.splitext(os.path.basename(f))[0]
        edf = os.path.join(edf_dir, f"{serial}.edf")
        if not os.path.exists(edf):
            continue
        sf, dur = _edf_sfreq(edf)
        ev = read_events(f, sf)
        labs = [_norm_label(l) for _, l in ev]
        label_counter.update(set(labs))
        for k, (t, l) in enumerate(ev):
            if any(w in l.lower() for w in EYES_CLOSED_KEYWORDS):
                ender_counter[_norm_label(ev[k + 1][1]) if k + 1 < len(ev) else "<end of recording>"] += 1
        rows.append(dict(serial=serial,
                         has_photic=any("photic" in l for l in labs),
                         montage_change_after_start=any(("montage" in l) and (t > 1.0) for (t, _), l in zip(ev, labs)),
                         n_events=len(ev)))
    return pd.DataFrame(rows), label_counter, ender_counter


def ec_intervals(events, total_dur):
    out = []
    for k, (t, lab) in enumerate(events):
        if any(w in lab.lower() for w in EYES_CLOSED_KEYWORDS) and t < total_dur:   # v23.1: skip markers after the EDF end
            end = min(events[k + 1][0] if k + 1 < len(events) else total_dur, total_dur)
            if end > t:
                out.append((t, end))
    return out


def eo_intervals(events, total_dur):
    out = []
    for k, (t, lab) in enumerate(events):
        if any(w in lab.lower() for w in EYES_OPEN_KEYWORDS) and t < total_dur:   # v23.1: skip markers after the EDF end
            end = min(events[k + 1][0] if k + 1 < len(events) else total_dur, total_dur)
            if end > t:
                out.append((t, end))
    return out


def scorepochs(epochs_data, sfreq, fmin=FMIN, fmax=FMAX, nperseg_sec=SCOREPOCHS_NPERSEG_SEC):
    """scorEpochs (Fraschini et al., 2022, Sensors 22:2853): per channel, Welch PSD of every epoch,
    Spearman correlation between the PSDs of all epoch pairs, row-average -> per-epoch score; the
    scores are then averaged across channels. Higher score = epoch more representative of the
    subject's own spectral profile. epochs_data: [n_epochs, n_ch, n_times]."""
    f, P = welch(epochs_data, fs=sfreq, nperseg=int(nperseg_sec * sfreq), axis=-1)
    m = (f >= fmin) & (f <= fmax)
    P = P[..., m]                                       # [n_ep, n_ch, n_f]
    n_ep, n_ch, _ = P.shape
    R = np.argsort(np.argsort(P, axis=-1), axis=-1).astype(float)   # ranks along frequency
    R -= R.mean(-1, keepdims=True); R /= np.linalg.norm(R, axis=-1, keepdims=True)
    score = np.zeros(n_ep)
    for c in range(n_ch):
        rho = R[:, c] @ R[:, c].T                       # Spearman = Pearson on ranks
        score += (rho.sum(1) - 1.0) / (n_ep - 1)
    return score / n_ch


def psd_from_epochs(ep, sfreq, bandwidth):
    psds, freqs = psd_array_multitaper(ep, sfreq=sfreq, fmin=FMIN, fmax=FMAX, bandwidth=bandwidth,
                                       adaptive=PSD_ADAPTIVE, low_bias=PSD_LOW_BIAS,
                                       normalization=PSD_NORMALIZATION, remove_dc=True,
                                       output="power", verbose=False)
    return np.log10(np.clip(np.median(psds, axis=0), 1e-30, None)), freqs   # [n_ch, n_f], log10 V^2/Hz


def process_subject(row, verbose=False):
    """EC extraction (raw signal) -> >= 60 s check -> band-pass + average reference -> 4-s epochs ->
    global autoreject threshold -> ICA (Picard) fitted on the retained epochs of a 1-99 Hz copy ->
    MNE-ICALabel, keep 'brain' -> apply ICA -> resample 128 Hz -> autoreject (local) -> >= 15 clean
    epochs check -> scorEpochs selects 15 epochs -> multitaper PSD (1 Hz; 2 Hz sensitivity) -> median
    across epochs -> log10."""
    import autoreject
    from mne_icalabel import label_components
    serial, lab = row["serial"], row["label"]
    base = dict(serial=serial, label=lab, split=row.get("split"), age=row.get("age"))
    edf = os.path.join(EDF_DIR, f"{serial}.edf"); evf = os.path.join(EVENT_DIR, f"{serial}.json")
    if not (os.path.exists(edf) and os.path.exists(evf)):
        return {**base, "status": "missing EDF/event file"}
    try:
        raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
        raw.rename_channels({ch: ch.split("-")[0].strip() for ch in raw.ch_names})
        avail = {ch.upper(): ch for ch in raw.ch_names}
        if not all(c.upper() in avail for c in CANONICAL):
            return {**base, "status": "missing EEG channels"}
        raw.pick([avail[c.upper()] for c in CANONICAL])
        raw.rename_channels(dict(zip(raw.ch_names, CH_LABELS)))
        raw.set_channel_types({c: "eeg" for c in CH_LABELS})
        raw.set_montage(template_montage(), match_case=False, on_missing="raise")
        sf, dur = raw.info["sfreq"], raw.times[-1]
        ev = read_events(evf, sf)
        ec, eo = ec_intervals(ev, dur), eo_intervals(ev, dur)
        base.update(ec_sec_raw=sum(b - a for a, b in ec), eo_sec_raw=sum(b - a for a, b in eo), n_ec_blocks=len(ec))
        if base["ec_sec_raw"] < MIN_EC_SEC:
            return {**base, "status": "EC < 60 s (raw)"}

        segs = [raw.copy().crop(a, b, include_tmax=False) for a, b in ec]
        raw_ec = mne.concatenate_raws(segs, verbose=False)          # boundaries annotated as BAD
        raw_ica = raw_ec.copy().filter(1.0, min(ICA_FIT_HIGH_FREQ, sf / 2 - 1), verbose=False)
        raw_ica.set_eeg_reference("average", verbose=False)
        raw_ana = raw_ec.copy().filter(FILTER_L_FREQ, FILTER_H_FREQ, verbose=False)
        raw_ana.set_eeg_reference("average", verbose=False)

        ep_ica = mne.make_fixed_length_epochs(raw_ica, duration=WIN_SEC, reject_by_annotation=True,
                                              preload=True, verbose=False)
        base["n_epochs_raw"] = len(ep_ica)
        if len(ep_ica) < N_EPOCHS_EQUAL:
            return {**base, "status": "fewer than 15 epochs (raw)"}
        rej = autoreject.get_rejection_threshold(ep_ica, random_state=AR_RANDOM_STATE, verbose=False)
        ep_fit = ep_ica.copy().drop_bad(reject=rej, verbose=False)
        if len(ep_fit) < 10:
            ep_fit = ep_ica
        ica = mne.preprocessing.ICA(n_components=N_CH - 1, method=ICA_METHOD, fit_params=ICA_FIT_PARAMS,
                                    random_state=ICA_RANDOM_STATE, max_iter="auto", verbose=False)
        ica.fit(ep_fit, verbose=False)
        labels = label_components(ep_fit, ica, method="iclabel")["labels"]
        ica.exclude = [k for k, l in enumerate(labels) if l not in ICLABEL_KEEP]
        base.update(ic_labels=labels, n_ic_removed=len(ica.exclude))

        raw_ana = ica.apply(raw_ana, verbose=False)
        raw_ana.resample(TARGET_SFREQ, verbose=False)
        ep = mne.make_fixed_length_epochs(raw_ana, duration=WIN_SEC, reject_by_annotation=True,
                                          preload=True, verbose=False)
        ar = autoreject.AutoReject(n_interpolate=AR_N_INTERPOLATE, consensus=AR_CONSENSUS, cv=AR_CV,
                                   random_state=AR_RANDOM_STATE, n_jobs=1, verbose=False)
        ep_clean, log = ar.fit_transform(ep, return_log=True)
        base.update(n_epochs_clean=len(ep_clean), n_epochs_dropped_ar=int(log.bad_epochs.sum()),
                    pct_cells_interpolated=float(100 * (log.labels == 2).mean()))
        if len(ep_clean) < N_EPOCHS_EQUAL:
            return {**base, "status": "fewer than 15 clean epochs (post-preprocessing)"}

        X = ep_clean.get_data()                                   # [n, 19, 512] volts
        score = scorepochs(X, TARGET_SFREQ)
        sel = np.sort(np.argsort(score)[::-1][:N_EPOCHS_EQUAL])
        psd1, freqs = psd_from_epochs(X[sel], TARGET_SFREQ, PSD_BANDWIDTH)
        psd2, _ = psd_from_epochs(X[sel], TARGET_SFREQ, PSD_BANDWIDTH_SENS)
        psd_all, _ = psd_from_epochs(X, TARGET_SFREQ, PSD_BANDWIDTH)
        return {**base, "status": "included", "freqs": freqs, "psd": psd1, "psd_bw2": psd2,
                "psd_all_epochs": psd_all, "score_selected_mean": float(score[sel].mean()),
                "score_all_mean": float(score.mean())}
    except Exception as e:
        return {**base, "status": f"error: {repr(e)[:150]}"}


def load_annotations(path):
    ann = json.load(open(path)); name2lab = ann.get("class_name_to_label")
    rows = []
    for k, v in ann.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            split = "train" if "train" in k.lower() else "val" if "val" in k.lower() else "test" if "test" in k.lower() else k
            for e in v:
                lab = e.get("class_label", None)
                if lab is None and name2lab: lab = name2lab.get(e.get("class_name"))
                if lab is not None:
                    rows.append(dict(serial=str(e["serial"]), label=int(lab), split=split, age=e.get("age")))
    return rows


def _cached(row):
    p = os.path.join(SUBJ_CACHE_DIR, f"{row['serial']}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    r = process_subject(row)
    if not r["status"].startswith("error"):
        pickle.dump(r, open(p, "wb"))
    return r


def epsilon_sq(H, n, k=3):
    """Effect size for Kruskal-Wallis (Tomczak & Tomczak, 2014): (H - k + 1) / (n - k)."""
    return (H - k + 1) / (n - k)


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    U = mannwhitneyu(a, b, alternative="two-sided")[0]
    return 2 * U / (len(a) * len(b)) - 1          # P(a > b) - P(a < b)


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0, 1); return out


def compare_groups(vals):
    """vals: dict g -> 1-D array. KW + epsilon^2, Spearman trend with severity (0/1/2), pairwise MW
    (BH-FDR) + Cliff's delta, Normal vs Abnormal MW + Cliff's delta."""
    v = {g: np.asarray(vals[g], float)[np.isfinite(vals[g])] for g in (0, 1, 2)}
    if min(len(x) for x in v.values()) < 3:      # e.g. h95 never identifiable in one group
        nan = float("nan")
        return dict(H=nan, p=nan, eps2=nan, rho=nan, p_rho=nan,
                    med=[float(np.median(v[g])) if len(v[g]) else nan for g in (0, 1, 2)], iqr=None,
                    q_01=nan, q_12=nan, q_02=nan, delta_01=nan, delta_12=nan, delta_02=nan, p_NA=nan, delta_NA=nan)
    H, p = kruskal(v[0], v[1], v[2]); n = sum(len(x) for x in v.values())
    sev = np.concatenate([np.full(len(v[g]), g) for g in (0, 1, 2)])
    rho, prho = spearmanr(sev, np.concatenate([v[g] for g in (0, 1, 2)]))
    pw = [mannwhitneyu(v[a], v[b], alternative="two-sided")[1] for a, b in PAIRS]
    out = dict(H=H, p=p, eps2=epsilon_sq(H, n), rho=rho, p_rho=prho,
               med=[float(np.median(v[g])) for g in (0, 1, 2)],
               iqr=[tuple(np.percentile(v[g], [25, 75])) for g in (0, 1, 2)])
    for (a, b), pp, qq in zip(PAIRS, pw, bh_fdr(pw)):
        out[f"q_{a}{b}"] = qq; out[f"delta_{a}{b}"] = cliffs_delta(v[b], v[a])     # >0: later group higher
    ab = np.concatenate([v[1], v[2]])
    out["p_NA"] = mannwhitneyu(v[0], ab, alternative="two-sided")[1]; out["delta_NA"] = cliffs_delta(ab, v[0])
    return out


def design_matrix(basis, t):
    M = np.asarray(basis(t)); return M.reshape(M.shape[0], -1).T


def penalty_matrix(basis, order=PENALTY_ORDER):
    return np.asarray(gram_matrix(LinearDifferentialOperator(order), basis))


def gcv_curve(lam, Phi, Y, Pm):
    n = Phi.shape[0]; A = Phi.T @ Phi + lam * Pm
    S = Phi @ np.linalg.solve(A, Phi.T); edf = np.trace(S)
    Yhat = (S @ Y.T).T
    gcv = n * np.sum((Y - Yhat) ** 2, axis=1) / (n - edf) ** 2
    return float(gcv.mean()), float(edf)


def fit_penalized(Y): return (_SMOOTHER @ np.asarray(Y).T).T


def residualize_by_age(coefs, ages, n_knots=6, degree=3):
    groups = np.concatenate([np.full(len(coefs[g]), g) for g in (0, 1, 2)])
    a = np.concatenate([ages[g] for g in (0, 1, 2)]); ok = np.isfinite(a)
    st = SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False).fit((a[ok] - REFERENCE_AGE)[:, None])
    # age x group design matrix
    def design(age_vals, grp):
        S = st.transform((age_vals - REFERENCE_AGE)[:, None])
        Dg = np.column_stack([(grp == 1), (grp == 2)]).astype(float)
        return np.column_stack([np.ones(len(grp)), S, Dg, S * Dg[:, [0]], S * Dg[:, [1]]])
    X, Xr = design(a[ok], groups[ok]), design(np.full(ok.sum(), REFERENCE_AGE), groups[ok])
    flat = [c.copy() for g in (0, 1, 2) for c in coefs[g]]
    idx_ok = np.where(ok)[0]
    for ch in range(N_CH):
        Y = np.stack([flat[i][ch] for i in idx_ok])
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        Yadj = Y - (X @ beta - Xr @ beta)
        for i, y in zip(idx_ok, Yadj): flat[i][ch] = y
    out, k = {}, 0
    for g in (0, 1, 2):
        out[g] = flat[k:k + len(coefs[g])]; k += len(coefs[g])
    return out


def violin_points(ax, vals, ylabel, title=None):
    data = [np.asarray(vals[g], float)[np.isfinite(vals[g])] for g in (0, 1, 2)]
    parts = ax.violinplot(data, positions=[0, 1, 2], showextrema=False, widths=0.8)
    for pc, g in zip(parts["bodies"], (0, 1, 2)):
        pc.set_facecolor(GROUP_COLORS[g]); pc.set_alpha(0.35); pc.set_edgecolor("none")
    jr = np.random.default_rng(1)
    for g, d in zip((0, 1, 2), data):
        ax.scatter(g + jr.uniform(-0.18, 0.18, len(d)), d, s=4, color=GROUP_COLORS[g], alpha=0.5, lw=0)
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        ax.vlines(g, q1, q3, color="k", lw=3); ax.scatter([g], [med], color="k", s=28, zorder=5)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels([GROUP_NAMES[g] for g in (0, 1, 2)])
    ax.set_ylabel(ylabel)
    if title: ax.set_title(title)


def density_from_coefs(Z):
    """log10-PSD (smoothed) -> linear PSD -> density on [FMIN, FMAX] integrating to 1. [19, n_f]"""
    lin = np.power(10.0, PHI @ Z.T).T                                    # back-transform (positive)
    lin = np.maximum(lin, np.finfo(float).tiny)
    dens = lin / (lin @ TRAPZ_W)[:, None]
    assert np.all(dens > 0) and np.allclose(dens @ TRAPZ_W, 1.0, atol=1e-8)
    return dens


def d2_l2(Z, Wm):
    Q = np.einsum("ik,kl,il->i", Z, Wm, Z); C = Z @ Wm @ Z.T
    D = np.clip(Q[:, None] + Q[None] - 2 * C, 0, None); np.fill_diagonal(D, 0); return D


def d2_wasserstein(Z):
    dens = density_from_coefs(Z)
    cdf = np.stack([cumulative_trapezoid(p, GRID, initial=0.0) for p in dens]); cdf[:, -1] = 1.0
    Qf = np.stack([np.interp(QLEVELS, c, GRID) for c in cdf])           # quantile functions (Hz)
    D = ((Qf[:, None] - Qf[None]) ** 2).mean(-1); np.fill_diagonal(D, 0); return D     # W2^2 (Hz^2)


def d2_fisher_rao(Z):
    psi = np.sqrt(density_from_coefs(Z)) * np.sqrt(TRAPZ_W)             # unit vectors
    assert np.allclose((psi ** 2).sum(1), 1.0, atol=1e-8)
    D = np.arccos(np.clip(psi @ psi.T, -1, 1)) ** 2; np.fill_diagonal(D, 0); return D  # rad^2


def d2_stack(coefs, metric):
    return {g: np.stack([METRICS[metric](Z) for Z in coefs[g]]) for g in (0, 1, 2)}


def variogram(D2s, D=DIST_GC, nbins=NBINS_GROUP):
    """D2s: [n_subj, 19, 19] squared dissimilarities -> (lag centres, gamma, pair counts).
    gamma(h) = 1/(2 N(h)) sum d^2 over all subjects' pairs in the bin (Giraldo et al., 2011)."""
    edges, b = lag_bins(D, nbins); cen = 0.5 * (edges[:-1] + edges[1:])
    g = D2s[:, IU[0], IU[1]]                                    # [n, 171]
    num = np.bincount(b, weights=g.sum(0), minlength=nbins); cnt = np.bincount(b, minlength=nbins) * len(D2s)
    m = cnt > 0
    return cen[m], 0.5 * num[m] / cnt[m], cnt[m]


def exponential(h, c0, c1, a): return c0 + c1 * (1 - np.exp(-h / a))


def spherical(h, c0, c1, a):
    r = np.minimum(h / a, 1.0); return c0 + c1 * (1.5 * r - 0.5 * r ** 3)


def gaussian(h, c0, c1, a): return c0 + c1 * (1 - np.exp(-(h / a) ** 2))


def _matern_corr(h, a, nu):
    r = np.sqrt(2 * nu) * np.maximum(np.asarray(h, float), 1e-10) / a
    return np.where(np.asarray(h) <= 1e-10, 1.0, (2 ** (1 - nu) / _gamma_fn(nu)) * r ** nu * _kv(nu, r))


def matern15(h, c0, c1, a): return c0 + c1 * (1 - _matern_corr(h, a, 1.5))


def matern25(h, c0, c1, a): return c0 + c1 * (1 - _matern_corr(h, a, 2.5))


def h95(model, a):
    """Practical range: distance at which the model reaches 95 % of the partial sill. Converts the
    model-specific scale parameter a into a quantity comparable across models."""
    if model == "spherical": return a
    if model == "exponential": return -np.log(0.05) * a
    if model == "Gaussian": return np.sqrt(-np.log(0.05)) * a
    nu = 1.5 if "1.5" in model else 2.5
    return brentq(lambda h: _matern_corr(h, a, nu) - 0.05, 1e-6 * a, 50 * a)


def fit_variogram(name, cen, gam, cnt, tol=0.01):
    f = MODELS[name]; hmax, gmax = cen.max(), gam.max()
    lo, hi = [0, 0, 1e-3], [gmax, 5 * gmax, A_MAX_FACTOR * hmax]
    sig = 1 / np.sqrt(np.maximum(cnt, 1)); best = None
    for a0 in (0.25 * hmax, 0.5 * hmax, hmax, 2 * hmax):
        p0 = [min(gam.min(), 0.9 * gmax), max(gam.max() - gam.min(), 1e-6), min(a0, 0.99 * hi[2])]
        try:
            popt, _ = curve_fit(f, cen, gam, p0=p0, bounds=(lo, hi), sigma=sig, maxfev=20000)
        except Exception:
            continue
        rss = float(np.sum(((gam - f(cen, *popt)) / sig) ** 2))
        if best is None or rss < best[1]: best = (popt, rss)
    if best is None: return None
    popt, rss = best; n, k = len(cen), 3; pred = f(cen, *popt)
    aicc = n * np.log(rss / n + 1e-300) + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.nan)
    hr = h95(name, popt[2]); on_bound = bool(popt[2] >= hi[2] * (1 - tol) or popt[1] >= hi[1] * (1 - tol))
    return dict(model=name, nugget=popt[0], psill=popt[1], sill=popt[0] + popt[1], a=popt[2], h95=hr,
                rmse=float(np.sqrt(np.mean((pred - gam) ** 2))),
                r2=float(1 - np.sum((gam - pred) ** 2) / (np.sum((gam - gam.mean()) ** 2) + 1e-12)),
                aicc=aicc, on_bound=on_bound, identifiable=bool((hr <= hmax) and not on_bound))


def akaike_weights(fits):
    a = np.array([f["aicc"] for f in fits]); w = np.exp(-0.5 * (a - np.nanmin(a))); return w / np.nansum(w)


def group_level_table(metric="L2", variant="raw", D=DIST_GC):
    rows = []
    for g in (0, 1, 2):
        cen, gam, cnt = variogram(D2[(metric, variant)][g], D); EMP[(metric, variant, g)] = (cen, gam, cnt)
        fits = [f for f in (fit_variogram(m, cen, gam, cnt) for m in MODELS) if f is not None]
        for f, w in zip(fits, akaike_weights(fits)):
            rows.append(dict(metric=metric, variant=variant, group=GROUP_NAMES[g], akaike_w=w, hmax=cen.max(), **f))
    return pd.DataFrame(rows)


def bootstrap_group(D2s, model, n_boot=N_BOOT, seed=SEED):
    r = np.random.default_rng(seed); n = len(D2s); out = []
    for _ in range(n_boot):
        cen, gam, cnt = variogram(D2s[r.integers(0, n, n)])
        f = fit_variogram(model, cen, gam, cnt)
        if f: out.append((f["sill"], f["h95"], f["identifiable"]))
    return np.array(out, float)


def observed_endpoints(D2s, D=DIST_GC, nbins=NBINS_SUBJECT):
    """Per subject: AUC of the empirical variogram over the sampled lags (trapezoid between the
    first and last bin centre, divided by that span -> lag-averaged semivariance, same units as gamma),
    short-lag semivariance (adjacent electrodes), long-lag semivariance (upper distance tertile)
    and the short/long ratio."""
    edges, b = lag_bins(D, nbins); cen = 0.5 * (edges[:-1] + edges[1:])
    G = 0.5 * D2s[:, IU[0], IU[1]]
    gam = np.stack([np.bincount(b, weights=row, minlength=nbins) / np.maximum(np.bincount(b, minlength=nbins), 1) for row in G])
    ok = np.bincount(b, minlength=nbins) > 0
    auc = _trapz(gam[:, ok], cen[ok], axis=1) / (cen[ok][-1] - cen[ok][0])
    hD = D[IU]; long_mask = hD >= np.quantile(hD, 2 / 3)       # upper tertile under the geometry used
    short, long_ = G[:, SHORT_MASK].mean(1), G[:, long_mask].mean(1)
    return dict(AUC=auc, short=short, long=long_, ratio=short / long_, gamma=gam, cen=cen[ok])


def subject_model(D2s, model=COMMON_MODEL, D=DIST_GC, nbins=NBINS_SUBJECT):
    out = []
    for s in range(len(D2s)):
        cen, gam, cnt = variogram(D2s[[s]], D, nbins)
        out.append(fit_variogram(model, cen, gam, cnt) if len(cen) >= 4 else None)
    return out


def endpoint_table(D2g, D=DIST_GC):
    ep = {g: observed_endpoints(D2g[g], D) for g in (0, 1, 2)}
    fits = {g: subject_model(D2g[g], D=D) for g in (0, 1, 2)}
    vals = {k: {g: ep[g][k] for g in (0, 1, 2)} for k in ("AUC", "short", "long", "ratio")}
    vals["sill"] = {g: np.array([f["sill"] if f else np.nan for f in fits[g]]) for g in (0, 1, 2)}
    vals["h95"] = {g: np.array([f["h95"] if (f and f["identifiable"]) else np.nan for f in fits[g]]) for g in (0, 1, 2)}
    ident = {g: np.array([bool(f and f["identifiable"]) for f in fits[g]]) for g in (0, 1, 2)}
    return vals, ident, ep


def results_table(vals_by_endpoint, label):
    rows = []
    for k, vals in vals_by_endpoint.items():
        c = compare_groups(vals)
        rows.append(dict(analysis=label, endpoint=ENDPOINT_LABELS[k],
                         **{f"median {GROUP_NAMES[g]}": c["med"][g] for g in (0, 1, 2)},
                         H=c["H"], p=c["p"], eps2=c["eps2"], rho=c["rho"],
                         q_NM=c["q_01"], q_MD=c["q_12"], q_ND=c["q_02"], delta_ND=c["delta_02"],
                         p_NA=c["p_NA"], delta_NA=c["delta_NA"]))
    return pd.DataFrame(rows)


def neighbourhood_semivariance(D2s):
    """V(j) = 1/(2 n_j) sum_{k in N(j)} d^2(X_j, X_k), N(j) = adjacent electrodes (frozen graph).
    Replaces Eq. 15 of the previous draft (mean dissimilarity with ALL other sensors)."""
    return 0.5 * (D2s * ADJ[None]).sum(2) / N_NEIGH[None]


def cluster_tests(X_by_group, adjacency=ADJ_SPARSE, n_perm=N_PERM, tfce=False, seed=SEED):
    """X_by_group: dict g -> [n_g, n_features] (log-transformed to reduce skewness; permutation
    inference is exact regardless). Returns omnibus (F, 3 groups) and Normal vs Abnormal (t)."""
    from scipy.stats import f as fdist, t as tdist
    Xs = [np.log(X_by_group[g]) if np.all(X_by_group[g] > 0) else X_by_group[g] for g in (0, 1, 2)]
    n = [len(x) for x in Xs]
    from scipy.stats import f_oneway, ttest_ind
    _Fo = f_oneway(*Xs, axis=0).statistic; _to = np.abs(ttest_ind(np.concatenate(Xs[1:]), Xs[0], axis=0).statistic)
    thr_F = dict(start=0, step=max(np.nanmax(_Fo), 1e-3) / 100) if tfce else fdist.ppf(1 - ALPHA, 2, sum(n) - 3)
    F, clF, pF, _ = permutation_cluster_test(Xs, threshold=thr_F, n_permutations=n_perm, adjacency=adjacency,
                                             tail=1, seed=seed, out_type="mask", verbose=False)
    A, B = Xs[0], np.concatenate([Xs[1], Xs[2]])
    thr_t = dict(start=0, step=max(np.nanmax(_to), 1e-3) / 100) if tfce else tdist.ppf(1 - ALPHA / 2, len(A) + len(B) - 2)
    tv, clt, pt, _ = permutation_cluster_test([B, A], threshold=thr_t, n_permutations=n_perm, adjacency=adjacency,
                                              stat_fun=ttest_ind_no_p, tail=0, seed=seed, out_type="mask", verbose=False)
    # mask of significant channels
    def sig_mask(cl, p, shape):
        m = np.zeros(shape, bool)
        for c, pp in zip(cl, p):
            if pp < ALPHA: m |= np.asarray(c).reshape(shape)
        return m
    if tfce:   # with TFCE every feature is its own "cluster"
        mF, mt = np.asarray(pF).reshape(F.shape) < ALPHA, np.asarray(pt).reshape(tv.shape) < ALPHA
    else:
        mF, mt = sig_mask(clF, pF, F.shape), sig_mask(clt, pt, tv.shape)
    return dict(F=F, mask_F=mF, clusters_F=[(np.asarray(c).reshape(F.shape), p) for c, p in zip(clF, pF)] if not tfce else None,
                t=tv, mask_t=mt, clusters_t=[(np.asarray(c).reshape(tv.shape), p) for c, p in zip(clt, pt)] if not tfce else None,
                min_p_F=float(np.min(pF)) if len(pF) else 1.0, min_p_t=float(np.min(pt)) if len(pt) else 1.0)


def topo(ax, values, vlim, cmap, title, mask=None):
    im, _ = mne.viz.plot_topomap(values, POS2D, axes=ax, show=False, cmap=cmap, vlim=vlim, sphere=SPHERE_TOPO,
                                 contours=0, sensors=True, mask=mask, mask_params=MASK_PARAMS, extrapolate="head")
    ax.set_title(title, fontsize=9); return im


def topo_grid(metrics, variant="raw", tfce=False, name="F4_sensor_topographies"):
    """Rows = metrics. Columns: group medians (shared scale) -> % difference Abnormal vs Normal ->
    omnibus F (circles = significant) -> Normal vs Abnormal t (circles = significant). AJJ #106."""
    fig, axes = plt.subplots(len(metrics), 6, figsize=(19, 3.2 * len(metrics)), squeeze=False,
                             gridspec_kw=dict(wspace=0.45))
    for i, m in enumerate(metrics):
        X = NSV[(m, variant)]; med = {g: np.median(X[g], 0) for g in (0, 1, 2)}
        lo, hi = min(v.min() for v in med.values()), max(v.max() for v in med.values())
        for j, g in enumerate((0, 1, 2)):
            im = topo(axes[i, j], med[g], (lo, hi), "viridis", f"{m}: {GROUP_NAMES[g]} (median)")
        plt.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.02).set_label(METRIC_UNITS[m], labelpad=2)
        ab = np.median(np.concatenate([X[1], X[2]]), 0)
        pct = 100 * (ab - med[0]) / med[0]; lim = np.abs(pct).max()
        im = topo(axes[i, 3], pct, (-lim, lim), "RdBu_r", "Impaired vs Normal (% median)")
        plt.colorbar(im, ax=axes[i, 3], fraction=0.046, pad=0.02)
        r = CLUST[(m, variant, tfce)]
        im = topo(axes[i, 4], r["F"], (0, max(r["F"].max(), 1)), "Purples", "Omnibus F (3 groups)", mask=r["mask_F"])
        plt.colorbar(im, ax=axes[i, 4], fraction=0.046, pad=0.02)
        lim = np.abs(r["t"]).max()
        im = topo(axes[i, 5], r["t"], (-lim, lim), "RdBu_r", "t: Impaired − Normal", mask=r["mask_t"])
        plt.colorbar(im, ax=axes[i, 5], fraction=0.046, pad=0.02)
    fig.suptitle(f"Neighbourhood semivariance ({variant}; {'TFCE' if tfce else 'cluster-mass'} permutation tests)", y=1.0)
    savefig(fig, name); plt.show()


def endpoint_row(D2g, label, D=DIST_GC, keep=None):
    if keep is not None:
        D2g = {g: D2g[g][keep[g]] for g in (0, 1, 2)}
    vals, _, _ = endpoint_table(D2g, D)
    return results_table({k: vals[k] for k in ("AUC", "short", "ratio", "sill")}, label)


def match_by_age(a0, a1, caliper=3.0):
    used, pairs = set(), []
    for i in np.argsort(a1):
        d = np.abs(a0 - a1[i]); d[list(used)] = np.inf; j = int(np.argmin(d))
        if d[j] <= caliper: used.add(j); pairs.append((j, i))
    return np.array(pairs)


def classical(S):
    bm = lambda lo, hi: S[:, (GRID >= lo) & (GRID < hi)].mean(1)
    d = {f"{b}": bm(*r).mean() for b, r in BANDS.items()}; a = bm(*BANDS["alpha"])
    d["alpha gradient (post-ant)"] = a[POST].mean() - a[ANT].mean()
    m = (GRID >= 7) & (GRID <= 13); d["posterior PAF (Hz)"] = float(GRID[m][np.argmax(S[POST][:, m].mean(0))])
    return d
