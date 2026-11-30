"""PSD-functional Transformer with geostatistical spatial-attention bias.

Reusable definitions extracted from the companion notebook
``notebooks/02_psd_functional_transformer.ipynb``. Function and class bodies are kept verbatim; where the
notebook redefined a name while iterating, only the final version is kept.

These modules are a library of the paper's building blocks. End-to-end
execution (data loading, configuration, training) lives in the notebooks:
some functions expect configuration constants or a fitted montage that the
notebooks set up. Import what you need, or read the notebook for the full
pipeline.
"""


import os, glob, json, pickle
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mne
from mne.time_frequency import psd_array_multitaper
from mne_icalabel import label_components
from skfda.representation.basis import BSplineBasis, FourierBasis
from skfda.misc.operators import gram_matrix, LinearDifferentialOperator
from joblib import Parallel, delayed
from tqdm.auto import tqdm
import random
import warnings as _warnings
from mne.channels.layout import _find_topomap_coords
from scipy.optimize import curve_fit
from scipy.special import kv as _kv, gamma as _gamma_fn
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import shutil, glob, os
from scipy import stats
from scipy import stats as _st_tost
import matplotlib.pyplot as plt
from collections import defaultdict as _dd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from scipy.stats import mannwhitneyu
from collections import OrderedDict
from scipy.stats import kruskal, spearmanr
import glob
from scipy.stats import spearmanr
import mne, numpy as np, matplotlib.pyplot as plt, warnings
import glob as _glob
import os, json


# --- Configuration constants (from the notebook) ---
BASE_DIR = "/content/drive/MyDrive/Carpeta_Doctorado/data_completa/caueeg-dataset"
EDF_DIR   = os.path.join(BASE_DIR, "signal", "edf")     # {serial}.edf: grabación continua completa
EVENT_DIR = os.path.join(BASE_DIR, "event")             # {serial}.json: marcadores de eventos
DEMENTIA_JSON = os.path.join(BASE_DIR, "dementia-no-overlap.json")   # etiquetas Normal/MCI/Demencia + edad
EYES_CLOSED_KEYWORDS = ["eyes closed", "eye closed", "closed"]
EYES_OPEN_KEYWORDS   = ["eyes open", "eye open"]        # solo para el diagnóstico EC/EO (no se analiza)
WIN_SEC      = 4.0     # duración (s) de cada época de análisis, cortada de bloques Eyes-Closed
TARGET_SFREQ = 128     # Hz -- remuestreo antes de la PSD (v12: 128, no 100 como en v20)
FILTER_L_FREQ   = 1.0          # Hz, filtro pasabanda (aplicado ANTES de remuestrear)
FILTER_H_FREQ   = 45.0         # Hz, por encima de FMAX, evita artefactos de borde
PSD_ADAPTIVE      = False
PSD_LOW_BIAS      = True
PSD_NORMALIZATION = "length"
PSD_REMOVE_DC     = True
PSD_SCALE     = "log10"        # confirmado en geo v12 (recomendado para suavizar)
ICA_CLEAN   = True
ICA_METHOD  = "picard"
ICA_FIT_PARAMS = dict(ortho=False, extended=True)
ICA_RANDOM_STATE = 97
ICLABEL_FIT_HIGH_FREQ = 99.0
PTP_REJECT_UV = 150.0
FLATLINE_UV   = 0.5
N_PER_GROUP = None   # sin tope: usa todos los sujetos disponibles por grupo
N_JOBS = os.cpu_count()
CHUNK_SIZE = 40
CACHE_DIR = "/content/drive/MyDrive/Carpeta_Doctorado/cache_stcwt_psd_v21"
CHECKPOINT_PATH = os.path.join(CACHE_DIR, "psd_windows_v21_partial.pkl")
N_BASIS_RICH   = 40
BSPLINE_ORDER  = 4
LAMBDA_GRID    = np.logspace(-6, 6, 41)
PENALTY_ORDER  = 2
FUNC_FIT_SAMPLE = 4000            # nº de curvas (ventana x canal) para elegir base+lambda por GCV
SPATIAL_SUBSAMPLE = 3000
NBINS_VARIOGRAM   = 9             # igual que geo v12
USE_AGE      = True
FEATURE_MODE = "conn"    # "none" | "geo" | "conn"
USE_SPATIAL = _USE_SPATIAL_BACKUP
N_SPLITS     = 5
CV_EPOCHS    = 200    # AUMENTADO (antes 50). CEEDNet (Kim et al. 2023, mismo dataset CAUEEG)
CV_PATIENCE  = 25      # AUMENTADO (antes 10), proporcional al nuevo presupuesto de épocas.
WARMUP_EPOCHS = 5      # NUEVO: épocas de calentamiento lineal antes del decaimiento coseno.
USE_TTA      = True
TTA_N        = 8
ENSEMBLE_K   = 3
MIXUP_ALPHA  = 0.2
AUG_STRENGTH = 1.0
GEO_BANDS = {"low":(1.0,4.0),"theta":(4.0,8.0),"alpha":(8.0,13.0),"beta":(13.0,30.0)}
FEAT_PROJ_DIM = 32
REGION_ID = np.array([0,0,0,0,0,0,0, 2,1,1,1,2, 2,3,3,3,2, 4,4], dtype=np.int64)
CANONICAL = ['Fp1','Fp2','F7','F3','FZ','F4','F8','T3','C3','CZ','C4','T4',
             'T5','P3','PZ','P4','T6','O1','O2']
POSITIONS = [(0,1),(0,3),(1,0),(1,1),(1,2),(1,3),(1,4),
             (2,0),(2,1),(2,2),(2,3),(2,4),
             (3,0),(3,1),(3,2),(3,3),(3,4),(4,1),(4,3)]
N_CH = len(CANONICAL)
_LEGACY_TO_MODERN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
_DISPLAY = {c: c.replace("FZ", "Fz").replace("CZ", "Cz").replace("PZ", "Pz") for c in CANONICAL}
_CH_LABELS = [_DISPLAY[c] for c in CANONICAL]
XYZ = np.vstack([_pos["ch_pos"][ch] for ch in _mod_names])            # metros, coords de cabeza
DIST_GC = 100.0 * HEAD_RADIUS_M * _central                            # great-circle (cm): PRIMARIA
POS2D = POS2D / np.max(np.linalg.norm(POS2D, axis=1))                 # radio 1; +y = anterior
ELECTRODE_XY = POS2D.astype(np.float32)                               # direcciones de anisotropía
DIST_2D = np.sqrt(((POS2D[:, None, :] - POS2D[None, :, :]) ** 2).sum(-1))   # 2-D (a.u.): sensibilidad
NUM_CLASSES = 2
GROUP_NAMES = {0: "Normal", 1: "MCI", 2: "Dementia"}
EXP_SEQ_LEN = int(round(WIN_SEC * TARGET_SFREQ))    # solo para nombres de corrida (compat. v20)
EXP_NAME = (f"psdfunc_win{WIN_SEC:g}s_age{'on' if USE_AGE else 'off'}_feat{FEATURE_MODE}_"
            f"spatial{'on' if USE_SPATIAL else 'off'}_tta{TTA_N if USE_TTA else 0}_ens{ENSEMBLE_K}")
SEED = ICA_RANDOM_STATE          # misma semilla que la ICA, por coherencia
DETERMINISTIC = False            # True = algoritmos deterministas de torch (mas lento, repetible bit-a-bit)
_MODERN_MONTAGE_MAP = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8",
                        "FZ": "Fz", "CZ": "Cz", "PZ": "Pz"}
CACHE_PATH_WIN = os.path.join(CACHE_DIR, "psd_windows_v21.pkl")
BASIS_TYPE = min(results, key=lambda k: results[k]["gcv"])
BASIS = results[BASIS_TYPE]["basis"]
LAMBDA_STAR = results[BASIS_TYPE]["lam"]
W = np.asarray(BASIS.gram_matrix())
N_BASIS = Phi_full.shape[1]
A_ = Phi_full.T @ Phi_full + LAMBDA_STAR * Pmat_full
COEF_PATH = os.path.join(CACHE_DIR, f"coef_v21_{BASIS_TYPE}_nb{N_BASIS}.npy")
DIST = DIST_GC   # v29: great-circle (3-D), alineado con geo v23.1 (antes: proyección 2-D)
MODELS = {"exponential": exponential, "spherical": spherical, "gaussian": gaussian,
          "matern15": matern15, "matern25": matern25}
A_MAX_FACTOR = 3.0   # escala 'a' permitida hasta 3 x el lag máximo observado (si no, se marca)
BEST_MODEL = min(fits, key=lambda k: fits[k]['aicc'])   # v29: selección por AICc (antes: RMSE)
C = (sill_total - gamma_full) / (sill_total + 1e-8)
SPATIAL_C = np.clip(C, 0.0, 1.0).astype(np.float32)
COEF_STD = COEF.std(axis=(0,1), keepdims=True) + 1e-6     # [1,1,n_basis], escala por coeficiente
RESULTS_PATH = os.path.join(CACHE_DIR, "cv_results.json")
V19_RESULTS_PATH = "/content/drive/MyDrive/Carpeta_Doctorado/cache_stcwt/cv_results.json"
_USE_SPATIAL_BACKUP = USE_SPATIAL
CONFIG_VARIANTS = [
    dict(name="base",       d_model=D_MODEL, num_heads=NUM_HEADS, use_spatial=True),
    dict(name="wide",       d_model=192,      num_heads=NUM_HEADS, use_spatial=True),
    dict(name="no_spatial", d_model=D_MODEL, num_heads=NUM_HEADS, use_spatial=False),
]
PSD_LINEAR = X_psd if PSD_SCALE != "log10" else (10.0 ** X_psd)   # potencia en escala lineal para integrar
CLASSIFIERS = {
    "ml_logreg":       make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "ml_svm_rbf":      make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, class_weight="balanced")),
    "ml_random_forest":RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=0),
    "ml_hist_gb":      HistGradientBoostingClassifier(random_state=0),
}
MNE_TOPO_INFO = _build_topomap_info()
EXTERNAL_DS_ROOT = "/content/ds004504"
EXTERNAL_USE_DERIVATIVES = True   # True = usa el preprocesado de los autores (recomendado)
BIN_EXT = {"C": 0, "A": 1, "F": 1}                                    # Normal=0 ; Anormal (AD/FTD)=1
FINAL_ENSEMBLE_K = 3
N_BASIS_BAND = 10  # basis chica por banda -- no hace falta tanta resolución como en banda ancha
GEO_BAND_LIST = list(GEO_BANDS.items())
N_BANDS = len(GEO_BAND_LIST)
COEF_BAND_PATH = os.path.join(CACHE_DIR, f"coef_band_v23_nb{N_BASIS_BAND}.npy")
T_LEN = 3  # ventanas de 4s consecutivas por muestra -> 12s de contexto temporal


# --- Definitions ---

def seed_everything(seed=97):
    """Fija random, numpy, torch y CUDA de una sola vez. cudnn.benchmark queda activo
    (velocidad); para repetibilidad bit-a-bit, pon DETERMINISTIC=True en el CONFIG."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reject_bad_epochs(epochs_data):
    """epochs_data: lista de arrays [19, win_samples] EN VOLTIOS (como los devuelve MNE). Descarta
    cualquier época donde la amplitud pico-a-pico de un canal exceda PTP_REJECT_UV, o donde un canal
    esté esencialmente plano (std bajo FLATLINE_UV) -- chequeo ligero SECUNDARIO (para artefactos no
    oculares: pops de electrodo, movimiento), aplicado DESPUÉS de la limpieza ICA/ICLabel."""
    ptp_thresh = PTP_REJECT_UV * 1e-6
    flat_thresh = FLATLINE_UV * 1e-6
    kept = []
    for ep in epochs_data:
        ptp = ep.max(axis=1) - ep.min(axis=1)
        std = ep.std(axis=1)
        if np.any(ptp > ptp_thresh) or np.any(std < flat_thresh):
            continue
        kept.append(ep)
    return kept, len(epochs_data) - len(kept)


def _parse_events_eyes_closed(event_path, total_duration_sec, sfreq, verbose=False):
    """event/{serial}.json es una lista plana de pares [onset_sample, label]. `onset` está en MUESTRAS
    al sfreq ORIGINAL del registro, por lo que se convierte a segundos via onset/sfreq. Un segmento
    Eyes-Closed corre desde un marcador 'Eyes Closed' hasta el SIGUIENTE evento de cualquier tipo (Eyes
    Open, deglución, Photic On, un nuevo montaje, ...) o el fin del registro -- esto excluye
    naturalmente segmentos no-resting / con artefactos sin necesitar el vocabulario completo de
    etiquetas."""
    raw_events = json.load(open(event_path))
    norm = []
    for e in raw_events:
        if not isinstance(e, (list, tuple)) or len(e) < 2:
            continue
        onset_sec = float(e[0]) / sfreq
        label = str(e[1])
        norm.append((onset_sec, label))
    norm.sort(key=lambda x: x[0])
    intervals = []
    for i, (onset, label) in enumerate(norm):
        if any(k in label.lower() for k in EYES_CLOSED_KEYWORDS):
            end = norm[i + 1][0] if i + 1 < len(norm) else total_duration_sec
            if end > onset:
                intervals.append((onset, end))
    if verbose:
        print(f"    [debug] eventos parseados (s): {norm}")
        print(f"    [debug] intervalos Eyes-Closed (s): {intervals}")
    return intervals


def _parse_events_eyes_open(event_path, total_duration_sec, sfreq, verbose=False):
    """Misma lógica que _parse_events_eyes_closed, pero para marcadores 'Eyes Open'. Se usa SOLO para
    reportar, diagnósticamente, cuánto del registro fue Eyes-Open vs. Eyes-Closed -- la señal Eyes-Open
    en sí nunca se filtra/limpia/analiza."""
    raw_events = json.load(open(event_path))
    norm = []
    for e in raw_events:
        if not isinstance(e, (list, tuple)) or len(e) < 2:
            continue
        onset_sec = float(e[0]) / sfreq
        label = str(e[1])
        norm.append((onset_sec, label))
    norm.sort(key=lambda x: x[0])
    intervals = []
    for i, (onset, label) in enumerate(norm):
        if any(k in label.lower() for k in EYES_OPEN_KEYWORDS):
            end = norm[i + 1][0] if i + 1 < len(norm) else total_duration_sec
            if end > onset:
                intervals.append((onset, end))
    return intervals


def _total_duration(intervals):
    return sum(t1 - t0 for t0, t1 in intervals)


def _ica_fit_and_label(raw_ec_concat, sfreq, verbose=False):
    """Ajusta ICA + ICLabel UNA vez sobre los segmentos Eyes-Closed CONCATENADOS (no sobre el registro
    continuo completo) -- más rápido, y más relevante ya que Eyes-Open/Photic se descartan de todos
    modos. Devuelve el objeto ica con .exclude ya asignado (todo componente NO etiquetado "brain" por
    ICLabel); se aplica después a cada segmento por separado -- los pesos de ICA son puramente
    espaciales, así que aplicar la misma solución ajustada a cada segmento individual (en vez de a la
    concatenación) es válido y respeta los límites de cada segmento al cortar épocas de 4 s."""
    raw_fit = raw_ec_concat.copy()
    raw_fit.rename_channels(_MODERN_MONTAGE_MAP)
    raw_fit.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
    raw_fit.rename_channels({v: k for k, v in _MODERN_MONTAGE_MAP.items()})
    raw_fit.filter(l_freq=1.0, h_freq=min(ICLABEL_FIT_HIGH_FREQ, sfreq / 2 - 1), verbose=False)
    raw_fit.set_eeg_reference("average", verbose=False)   # requerido por ICLabel

    ica = mne.preprocessing.ICA(n_components=N_CH - 1, method=ICA_METHOD,
                                 fit_params=ICA_FIT_PARAMS, random_state=ICA_RANDOM_STATE,
                                 max_iter="auto", verbose=False)
    ica.fit(raw_fit, verbose=False)

    ic_labels = label_components(raw_fit, ica, method="iclabel")
    labels, probs = ic_labels["labels"], ic_labels["y_pred_proba"]
    exclude_idx = [i for i, lab in enumerate(labels) if lab != "brain"]
    ica.exclude = exclude_idx
    if verbose:
        print(f"    [debug] etiquetas de componentes ICA (prob): {list(zip(labels, np.round(probs, 2)))}")
        print(f"    [debug] excluidos (no-'brain'): {exclude_idx} / {len(labels)} componentes")
    return ica


def _load_dementia_annotations(json_path):
    """Carga dementia-no-overlap.json, agrupando TODOS los splits (train/val/test) en una sola muestra
    (igual que geo v12), etiquetando cada sujeto con su split original y su edad."""
    ann = json.load(open(json_path))
    print("  Claves de nivel superior en", os.path.basename(json_path), ":", list(ann.keys()))
    class_name_to_label = ann.get("class_name_to_label")
    split_keys = [k for k, v in ann.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
    print("  Claves de split detectadas:", split_keys)
    rows = []
    for split_key in split_keys:
        kl = split_key.lower()
        split_name = "train" if "train" in kl else "val" if "val" in kl else "test" if "test" in kl else split_key
        for entry in ann[split_key]:
            lab = entry.get("class_label")
            if lab is None and class_name_to_label is not None:
                lab = class_name_to_label.get(entry.get("class_name"))
            if lab is None:
                continue
            rows.append({"serial": str(entry["serial"]), "label": int(lab), "split": split_name,
                         "age": entry.get("age")})
    return rows


def _epochs_to_psd_per_window(epochs_arr, sfreq):
    """epochs_arr: [n_epochs, 19, n_times] a `sfreq` Hz (ya filtrado/limpiado/remuestreado). ->
    psd_win [n_epochs, 19, n_freq], freqs [n_freq]. A diferencia de geo v12 (que agrega con la
    mediana/media a través de épocas), aquí se devuelve el PSD de CADA ventana por separado -- el
    transformer entrena con granularidad de ventana, no de sujeto."""
    psds, freqs = psd_array_multitaper(
        epochs_arr, sfreq=sfreq, fmin=FMIN, fmax=FMAX,
        adaptive=PSD_ADAPTIVE, low_bias=PSD_LOW_BIAS,
        normalization=PSD_NORMALIZATION, remove_dc=PSD_REMOVE_DC,
        output="power", verbose=False,
    )                                                        # [n_epochs, 19, n_freq]
    if PSD_SCALE == "log10":
        psds = np.log10(np.clip(psds, 1e-20, None))
    return psds.astype(np.float32), freqs.astype(np.float32)


def _process_one_subject_windows(row, verbose=False):
    """Procesa UN sujeto de punta a punta -- idéntico a _process_one_subject de geo v12 hasta el corte
    en épocas de 4 s inclusive (cargar EDF -> seleccionar/reordenar canales -> parsear intervalos
    Eyes-Closed -> recortar SOLO esos intervalos -> ICA/ICLabel -> filtrar/re-referenciar/remuestrear
    cada segmento -> cortar épocas de 4 s sin solape -> rechazo QC) y luego calcula el PSD POR VENTANA
    (no agregado). Self-contained para poder llamarse desde workers paralelos (joblib)."""
    serial, lab, split, age = row["serial"], row["label"], row["split"], row["age"]
    if lab not in (0, 1, 2):
        return {"serial": serial, "skipped_reason": "etiqueta inválida"}

    edf_path = os.path.join(EDF_DIR, f"{serial}.edf")
    event_path = os.path.join(EVENT_DIR, f"{serial}.json")
    if not (os.path.exists(edf_path) and os.path.exists(event_path)):
        return {"serial": serial, "skipped_reason": "falta edf/event"}

    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        raw.rename_channels({ch: ch.split("-")[0] for ch in raw.ch_names})
        avail = {ch.upper(): ch for ch in raw.ch_names}
        pick_names = [avail[c.upper()] for c in CANONICAL if c.upper() in avail]
        if len(pick_names) != N_CH:
            return {"serial": serial, "skipped_reason": f"solo {len(pick_names)}/{N_CH} canales EEG"}
        raw.pick(pick_names); raw.reorder_channels(pick_names)

        sfreq = raw.info["sfreq"]
        total_dur = raw.times[-1]
        ec_intervals = _parse_events_eyes_closed(event_path, total_dur, sfreq, verbose=verbose)
        eo_intervals = _parse_events_eyes_open(event_path, total_dur, sfreq, verbose=False)
        ec_minutes = _total_duration(ec_intervals) / 60.0
        eo_minutes = _total_duration(eo_intervals) / 60.0
        if not ec_intervals:
            return {"serial": serial, "skipped_reason": "sin intervalo Eyes-Closed"}

        segments = [raw.copy().crop(tmin=t0, tmax=min(t1, total_dur), include_tmax=False)
                    for (t0, t1) in ec_intervals]

        if ICA_CLEAN:
            raw_ec_concat = mne.concatenate_raws([s.copy() for s in segments], verbose=False)
            ica = _ica_fit_and_label(raw_ec_concat, sfreq, verbose=verbose)

        epochs_data = []
        win_samples = int(round(WIN_SEC * TARGET_SFREQ))
        for seg in segments:
            seg.filter(l_freq=FILTER_L_FREQ, h_freq=FILTER_H_FREQ, verbose=False)
            seg.set_eeg_reference("average", verbose=False)
            if ICA_CLEAN:
                seg.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
                seg = ica.apply(seg, verbose=False)
            seg.resample(TARGET_SFREQ, verbose=False)
            data = seg.get_data()
            n_win = data.shape[1] // win_samples
            for w in range(n_win):
                s = w * win_samples
                epochs_data.append(data[:, s:s + win_samples])

        if not epochs_data:
            return {"serial": serial, "skipped_reason": "intervalo(s) Eyes-Closed < 1 ventana de 4s"}

        epochs_data, n_rejected = _reject_bad_epochs(epochs_data)
        if not epochs_data:
            return {"serial": serial, "skipped_reason": f"las {n_rejected} época(s) fallaron QC"}

        epochs_arr = np.stack(epochs_data, axis=0)             # [n_epochs, 19, win_samples]
        psd_win, freqs = _epochs_to_psd_per_window(epochs_arr, sfreq=TARGET_SFREQ)   # [n_epochs,19,n_freq]

        return {"serial": serial, "label": lab, "split": split, "age": age,
                "psd_windows": psd_win, "freqs": freqs, "n_windows": psd_win.shape[0],
                "n_epochs_rejected": n_rejected, "ec_minutes": ec_minutes, "eo_minutes": eo_minutes}
    except Exception as e:
        return {"serial": serial, "skipped_reason": repr(e)[:120]}


def _load_real_windows():
    rows = _load_dementia_annotations(DEMENTIA_JSON)
    if N_PER_GROUP is not None:
        capped, counts = [], {0: 0, 1: 0, 2: 0}
        for row in rows:
            lab = row["label"]
            if lab in counts and counts[lab] < N_PER_GROUP:
                capped.append(row); counts[lab] += 1
        rows = capped

    X_list, y_list, g_list, age_list = [], [], [], []
    freqs_ref = None; skipped = []; total_kept, total_rejected = 0, 0

    chunks = [rows[i:i + CHUNK_SIZE] for i in range(0, len(rows), CHUNK_SIZE)]
    for ci, chunk in enumerate(tqdm(chunks, desc="Chunks de sujetos")):
        results = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(_process_one_subject_windows)(row) for row in chunk)
        for r in results:
            if "skipped_reason" in r:
                skipped.append((r["serial"], r["skipped_reason"])); continue
            X_list.append(r["psd_windows"])
            y_list.append(np.full(r["n_windows"], r["label"], dtype=np.int64))
            g_list.append(np.full(r["n_windows"], r["serial"]))
            age_list.append(np.full(r["n_windows"], r["age"], dtype=np.float32))
            freqs_ref = r["freqs"] if freqs_ref is None else freqs_ref
            total_kept += r["n_windows"]; total_rejected += r["n_epochs_rejected"]

        with open(CHECKPOINT_PATH, "wb") as f:
            pickle.dump({"X_list": X_list, "y_list": y_list, "g_list": g_list, "age_list": age_list,
                        "freqs": freqs_ref, "chunks_done": ci + 1, "chunks_total": len(chunks)}, f)

    assert X_list, ("no se cargó ningún sujeto válido -- revisa BASE_DIR y el parseo de eventos "
                     "impreso arriba")
    n_total = total_kept + total_rejected
    if n_total > 0:
        print(f"  Rechazo QC (post-ICA): {total_kept}/{n_total} ventanas conservadas "
              f"({100*total_rejected/n_total:.1f}% rechazadas: ptp>{PTP_REJECT_UV:.0f}uV o "
              f"flat<{FLATLINE_UV:.1f}uV)")
    if skipped:
        print(f"  {len(skipped)} / {len(rows)} sujetos omitidos. Primeras razones:")
        for s in skipped[:8]: print("   ", s)

    X_psd = np.concatenate(X_list, 0).astype(np.float32)
    y3 = np.concatenate(y_list, 0)
    groups = np.concatenate(g_list, 0)
    ages_raw = np.concatenate(age_list, 0)
    return X_psd, freqs_ref, y3, groups, ages_raw


def design_matrix(basis, t):
    M = np.asarray(basis(t)); return M.reshape(M.shape[0], -1).T


def penalty_matrix(basis, order=PENALTY_ORDER):
    return np.asarray(gram_matrix(LinearDifferentialOperator(order), basis))


def gcv_curve(lam, Phi, Y, Pmat):
    n = Phi.shape[0]
    A = Phi.T @ Phi + lam * Pmat
    Ainv_Phit = np.linalg.solve(A, Phi.T)
    H = Phi @ Ainv_Phit
    edf = np.trace(H)
    coefs = Ainv_Phit @ Y.T
    Yhat = (Phi @ coefs).T
    rss_per_curve = np.mean((Y - Yhat)**2, axis=1) * n
    gcv_per_curve = rss_per_curve / n / max(1 - edf/n, 1e-6)**2
    return float(gcv_per_curve.mean()), float(edf)


def best_lambda(Phi, Y, Pmat, grid=LAMBDA_GRID):
    scores = [(lam,) + gcv_curve(lam, Phi, Y, Pmat) for lam in grid]
    lam, gcv, edf = min(scores, key=lambda s: s[1])
    return lam, gcv, edf, scores


def fit_penalized(Y):
    return (Ainv_Phit @ Y.T).T


def pairwise_dist(xy):
    return np.sqrt(((xy[:,None,:]-xy[None,:,:])**2).sum(-1))


def trace_variogram(coef_stack, W, D, nbins=NBINS_VARIOGRAM):
    iu = np.triu_indices(N_CH, 1); h = D[iu]
    edges = np.linspace(0, h.max()+1e-9, nbins+1); cen = 0.5*(edges[:-1]+edges[1:])
    num = np.zeros(nbins); cnt = np.zeros(nbins)
    b = np.clip(np.digitize(h, edges)-1, 0, nbins-1)
    for Z in coef_stack:
        dif = Z[iu[0]] - Z[iu[1]]
        gij = 0.5*np.einsum('pk,kl,pl->p', dif, W, dif)
        for bb, g in zip(b, gij):
            num[bb] += g; cnt[bb] += 1
    return cen, num/np.maximum(cnt,1), cnt


def exponential(h,c0,c1,a): return c0 + c1*(1 - np.exp(-h/a))


def spherical(h,c0,c1,a):
    r = np.minimum(h/a, 1.0); return c0 + c1*(1.5*r - 0.5*r**3)


def gaussian(h,c0,c1,a): return c0 + c1*(1 - np.exp(-(h/a)**2))


def _matern_corr(h, a, nu):
    r = np.sqrt(2*nu) * np.maximum(np.asarray(h, dtype=float), 1e-10) / a
    corr = (2**(1 - nu) / _gamma_fn(nu)) * (r**nu) * _kv(nu, r)
    return np.where(np.asarray(h) <= 1e-10, 1.0, corr)


def matern15(h,c0,c1,a): return c0 + c1*(1 - _matern_corr(h,a,1.5))


def matern25(h,c0,c1,a): return c0 + c1*(1 - _matern_corr(h,a,2.5))


def _h95(name, a):
    """Rango práctico: distancia a la que el modelo alcanza el 95% del partial sill
    (comparable entre modelos pese a que el parámetro de escala 'a' no lo es)."""
    if name == "spherical":   return a
    if name == "exponential": return -np.log(0.05) * a
    if name == "gaussian":    return np.sqrt(-np.log(0.05)) * a
    nu = 1.5 if name == "matern15" else 2.5
    from scipy.optimize import brentq
    return brentq(lambda h: _matern_corr(h, a, nu) - 0.05, 1e-6*a, 50*a)


def fit_variogram(name, cen, gam, cnt, tol=0.01):
    """Ajuste ponderado por nº de pares con arranque múltiple; devuelve AICc, h95 e
    identificabilidad. Réplica del fit_variogram de geo v23.1."""
    f = MODELS[name]; hmax, gmax = cen.max(), gam.max()
    lo, hi = [0, 0, 1e-3], [gmax, 5*gmax, A_MAX_FACTOR*hmax]
    sig = 1/np.sqrt(np.maximum(cnt, 1)); best = None
    for a0 in (0.25*hmax, 0.5*hmax, hmax, 2*hmax):
        p0 = [min(gam.min(), 0.9*gmax), max(gam.max()-gam.min(), 1e-6), min(a0, 0.99*hi[2])]
        try:
            popt, _ = curve_fit(f, cen, gam, p0=p0, bounds=(lo, hi), sigma=sig, maxfev=20000)
        except Exception:
            continue
        rss = float(np.sum(((gam - f(cen, *popt)) / sig) ** 2))
        if best is None or rss < best[1]: best = (popt, rss)
    if best is None: return None
    popt, rss = best; n, k = len(cen), 3; pred = f(cen, *popt)
    aicc = n*np.log(rss/n + 1e-300) + 2*k + (2*k*(k+1)/(n-k-1) if n-k-1 > 0 else np.nan)
    hr = _h95(name, popt[2]); on_bound = bool(popt[2] >= hi[2]*(1-tol) or popt[1] >= hi[1]*(1-tol))
    rmse = float(np.sqrt(np.mean((pred - gam) ** 2)))
    r2 = float(1 - np.sum((gam - pred) ** 2) / (np.sum((gam - gam.mean()) ** 2) + 1e-12))
    return dict(model=name, nugget=popt[0], psill=popt[1], sill=popt[0]+popt[1], a=popt[2],
                h95=hr, rmse=rmse, r2=r2, aicc=aicc, on_bound=on_bound,
                identifiable=bool((hr <= hmax) and not on_bound))


def augment_coef(z):
    s = AUG_STRENGTH
    if np.random.rand() < 0.7:
        z = z + np.random.randn(*z.shape).astype(np.float32) * COEF_STD[0] * 0.05 * s
    if np.random.rand() < 0.3:
        ch = np.random.choice(N_CH, np.random.randint(1, 3), replace=False)
        z[ch] = 0.0
    if np.random.rand() < 0.3:
        # mezcla leve con un vecino en la base (aproxima "jitter" en frecuencia)
        shift = np.roll(z, 1, axis=1)
        lam = np.random.uniform(0.0, 0.15) * s
        z = (1 - lam) * z + lam * shift
    return z


class CachedFuncDataset(Dataset):
    # constructor
    def __init__(self, COEF, y, ages, indices, augment=False):
        self.COEF, self.y, self.ages, self.idx, self.augment = COEF, y, ages, indices, augment
    # number of samples in the dataset
    def __len__(self): return len(self.idx)
    # return one sample from the dataset
    def __getitem__(self, i):
        j = self.idx[i]; z = np.array(self.COEF[j], dtype=np.float32)
        if self.augment: z = augment_coef(z)
        return torch.from_numpy(z).float(), torch.tensor(self.ages[j]).float(), int(self.y[j])


def make_loader(indices, augment, shuffle):
    ds = CachedFuncDataset(COEF, y, ages, indices, augment=augment)
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=NUM_WORKERS,
                      pin_memory=True, persistent_workers=NUM_WORKERS>0)


class TopoMapper2D(nn.Module):
    """Coloca el vector de features de cada canal (dim=H) en su posicion anatomica de una grilla 5x5.
    Sin eje temporal: aqui el 'canal' de la Conv2d es la dimension de features H (antes: freq x tiempo)."""
    # constructor
    def __init__(s, p): super().__init__(); s.p = p
    # map [B,19,H] to the [B,H,5,5] grid
    def forward(s, x):                      # x: [B,19,H]
        B, C, H = x.shape
        t = torch.zeros(B, H, 5, 5, device=x.device, dtype=x.dtype)
        for ch, (r, c) in enumerate(s.p):
            t[:, :, r, c] = x[:, ch]
        return t                            # [B,H,5,5]


class TopoUnmapper2D(nn.Module):
    # constructor
    def __init__(s, p): super().__init__(); s.p = p
    # map back from [B,H,5,5] to [B,19,H]
    def forward(s, x):                      # x: [B,H,5,5]
        return torch.stack([x[:, :, r, c] for (r, c) in s.p], 1)   # [B,19,H]


class SpatialFuncModule(nn.Module):
    """Suaviza espacialmente (vecinos anatomicos, kernel 3x3) el vector de features de cada canal.
    Analogo puramente espacial (Conv2d) del SpatioTemporalModule (Conv3d) de v19 -- aqui no hay eje
    temporal porque la entrada ya es una representacion funcional (coeficientes B-spline de la PSD)."""
    # constructor
    def __init__(s, ci, h=32, d=0.4):
        super().__init__()
        s.ic = nn.Conv2d(ci, h, 1)
        s.bs = nn.Sequential(nn.Conv2d(h, h, 1), nn.BatchNorm2d(h), nn.ReLU())
        s.bl = nn.Sequential(nn.Conv2d(h, h, 3, padding=1), nn.BatchNorm2d(h), nn.ReLU())
        s.bn = nn.BatchNorm2d(h); s.do = nn.Dropout(d)
    # apply the spatial convolution
    def forward(s, x):
        x = s.ic(x)
        return s.do(s.bn(s.bs(x) + s.bl(x)))


class SpatialAttention(nn.Module):
    """Multi-head con sesgo espacial geoestadistico-funcional aprendible (lambda por cabeza, init 0).
    Identico a v19; solo cambia el origen de `Bspatial` (geoestadistica funcional vs correlacion cruda)."""
    # constructor
    def __init__(self, d_model, num_heads, dropout, use_spatial=True):
        super().__init__()
        self.h, self.dk = num_heads, d_model // num_heads
        self.q = nn.Linear(d_model, d_model); self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model); self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout); self.use_spatial = use_spatial
        self.lam = nn.Parameter(torch.zeros(num_heads))
    # multi-head attention adding the Bspatial bias
    def forward(self, x, Bspatial):
        B, N, D = x.shape
        q = self.q(x).view(B,N,self.h,self.dk).transpose(1,2)
        k = self.k(x).view(B,N,self.h,self.dk).transpose(1,2)
        v = self.v(x).view(B,N,self.h,self.dk).transpose(1,2)
        scores = (q @ k.transpose(-2,-1)) / (self.dk ** 0.5)
        if self.use_spatial:
            scores = scores + self.lam.view(1,self.h,1,1) * Bspatial.view(1,1,N,N)
        attn = self.drop(torch.softmax(scores, -1))
        out = (attn @ v).transpose(1,2).reshape(B,N,D)
        return self.o(out), attn


class SpatialTransformerBlock(nn.Module):
    # constructor
    def __init__(s, dm=128, nh=4, ff=256, d=0.4, use_spatial=True):
        super().__init__()
        s.attn = SpatialAttention(dm, nh, d, use_spatial)
        s.n1 = nn.LayerNorm(dm); s.n2 = nn.LayerNorm(dm)
        s.ffn = nn.Sequential(nn.Linear(dm,ff),nn.ReLU(),nn.Dropout(d),nn.Linear(ff,dm),nn.Dropout(d))
    # spatial attention + feed-forward with residual
    def forward(s, x, B):
        a, w = s.attn(x, B); x = s.n1(x + a); x = s.n2(x + s.ffn(x)); return x, w


class FunctionalSpatialDescriptor(nn.Module):
    """Descriptor espacial (geo o conn) con la MISMA metrica funcional de Geoestadistica_Funcional_EEG
    (norma L2 ponderada por la matriz de Gram de la base B-spline), restringida a cada banda clasica
    para poder comparar de forma justa con v19 (misma dimension n_bands*5). W_banda se precalcula UNA
    sola vez (no depende del batch, no tiene parametros entrenables):
        W_banda[k,l] = sum_{f en banda} Phi[f,k]*Phi[f,l]*df
    (aproximacion de la integral de phi_k*phi_l restringida a la banda; Phi son las funciones base
    evaluadas en el grid de frecuencias de la PSD).
    mode='geo'  -> semivarianza en 3 anillos de distancia + anisotropia A-P/lateral (igual que las
                   Secciones 6-10 de geo v8), banda por banda.
    mode='conn' -> resumen agnostico a la geometria (mean/std/within/between/topk) sobre la MISMA
                   metrica funcional (baseline honesto: misma info, distinto resumen)."""
    # constructor
    def __init__(self, grid, Phi, bands, xy, region_id, mode="geo", dist_gc=None):
        super().__init__()
        self.mode = mode
        df = float(np.mean(np.diff(grid)))
        band_W, self.band_names = [], []
        for name, (lo, hi) in bands.items():
            idx = np.where((grid >= lo) & (grid < hi))[0]
            if len(idx) == 0: continue
            Pb = Phi[idx]                                   # [n_freq_en_banda, n_basis]
            band_W.append(Pb.T @ Pb * df)                   # [n_basis, n_basis]
            self.band_names.append(name)
        self.register_buffer("band_W", torch.tensor(np.stack(band_W), dtype=torch.float32))  # [nb,K,K]
        n = xy.shape[0]; off = ~np.eye(n, dtype=bool)
        self.register_buffer("off", torch.tensor(off.astype(np.float32)))
        if mode == "geo":
            # v29: anillos de distancia sobre la métrica great-circle (geo v23.1); si no se
            # pasa dist_gc se recae en la distancia 2-D (compatibilidad). Las direcciones A-P/
            # lateral siguen sobre la proyección 2-D xy, por ser direcciones y no distancias.
            d = dist_gc if dist_gc is not None else np.sqrt(((xy[:,None,:]-xy[None,:,:])**2).sum(-1))
            qs = np.quantile(d[off], [1/3, 2/3])
            dist = [d <= qs[0], (d > qs[0]) & (d <= qs[1]), d > qs[1]]
            dx = np.abs(xy[:,None,0]-xy[None,:,0]); dy = np.abs(xy[:,None,1]-xy[None,:,1])
            ap, lat = dy > dx, dx >= dy
            masks = np.stack([(m & off).astype(np.float32) for m in dist] +
                             [(ap & off).astype(np.float32), (lat & off).astype(np.float32)])
            masks = masks / (masks.sum((1,2), keepdims=True) + 1e-8)
            self.register_buffer("masks", torch.tensor(masks))
        else:
            same = (region_id[:,None] == region_id[None,:])
            within = (same & off).astype(np.float32); between = ((~same) & off).astype(np.float32)
            self.register_buffer("within", torch.tensor(within/(within.sum()+1e-8)))
            self.register_buffer("between", torch.tensor(between/(between.sum()+1e-8)))
        self.n_features = len(self.band_names) * 5

    # compute the descriptor from the coefficients
    def forward(self, coef):                     # coef: [B,19,n_basis]
        diff = coef.unsqueeze(2) - coef.unsqueeze(1)                        # [B,19,19,K]
        gamma = 0.5 * torch.einsum('bijk,nkl,bijl->bnij', diff, self.band_W, diff)  # [B,nb,19,19]
        B = gamma.shape[0]
        if self.mode == "geo":
            feat = torch.einsum('bnij,mij->bnm', gamma, self.masks)         # [B,nb,5]
            return feat.reshape(B, -1)
        c = gamma; offm = self.off; noff = offm.sum()
        mean = (c*offm).sum((-1,-2))/noff
        msq  = ((c**2)*offm).sum((-1,-2))/noff
        std  = torch.sqrt((msq-mean**2).clamp_min(0)+1e-8)
        within = (c*self.within).sum((-1,-2)); between = (c*self.between).sum((-1,-2))
        cf = c.reshape(B, c.shape[1], -1)[..., offm.reshape(-1).bool()]
        topk = cf.topk(min(5, cf.shape[-1]), dim=-1).values.mean(-1)
        return torch.stack([mean, std, within, between, topk], -1).reshape(B, -1)


class PSDFuncSTNet(nn.Module):
    """Entrada: coeficientes B-spline de la PSD por canal [B,19,n_basis] (representacion funcional
    confirmada en Geoestadistica_Funcional_EEG_v8). Sesgo de atencion espacial (Bspatial) derivado del
    mejor modelo de variograma funcional (metrica de Gram) ajustado sobre esos mismos coeficientes."""
    # constructor
    def __init__(s, n_basis, positions, spatial_C, grid, Phi, bands, xy, region_id,
                 use_age=True, use_spatial=True, feature_mode="none", feat_proj_dim=32,
                 hidden=32, d_model=128, num_heads=4, ff_dim=256, num_classes=2, dropout=0.4):
        super().__init__()
        s.use_age, s.fmode = use_age, feature_mode
        s.enc = nn.Sequential(nn.LayerNorm(n_basis), nn.Linear(n_basis, hidden), nn.GELU())
        s.map = TopoMapper2D(positions)
        s.sf = SpatialFuncModule(hidden, hidden, dropout)
        s.un = TopoUnmapper2D(positions)
        s.tok = nn.Sequential(nn.Linear(hidden, d_model), nn.LayerNorm(d_model), nn.ReLU(), nn.Dropout(dropout))
        s.t1 = SpatialTransformerBlock(d_model, num_heads, ff_dim, dropout, use_spatial)
        s.t2 = SpatialTransformerBlock(d_model, num_heads, ff_dim, dropout, use_spatial)
        s.ap = nn.AdaptiveAvgPool1d(1); s.mp = nn.AdaptiveMaxPool1d(1)
        inf = d_model*2 + (1 if use_age else 0)
        if feature_mode in ("geo", "conn"):
            s.desc = FunctionalSpatialDescriptor(grid, Phi, bands, xy, region_id, mode=feature_mode, dist_gc=DIST_GC)
            s.desc_proj = nn.Sequential(nn.LayerNorm(s.desc.n_features),
                                        nn.Linear(s.desc.n_features, feat_proj_dim), nn.ReLU())
            inf += feat_proj_dim
        s.head = nn.Linear(inf, num_classes)
        s.register_buffer("Bspatial", torch.from_numpy(spatial_C))
    # pass coefficients + age through the model and return the logit
    def forward(s, coef, age):                # coef: [B,19,n_basis]
        h = s.enc(coef)                        # [B,19,hidden]
        h = s.map(h); h = s.sf(h); h = s.un(h)  # suavizado espacial anatomico
        h = s.tok(h)                           # [B,19,d_model]
        h, _ = s.t1(h, s.Bspatial); h, a = s.t2(h, s.Bspatial)
        ht = h.transpose(1,2)
        feat = torch.cat([s.ap(ht).squeeze(-1), s.mp(ht).squeeze(-1)], 1)
        if s.use_age: feat = torch.cat([feat, age.unsqueeze(1)], 1)
        if s.fmode in ("geo", "conn"): feat = torch.cat([feat, s.desc_proj(s.desc(coef))], 1)
        return s.head(feat), a


def build_model():
    return PSDFuncSTNet(N_BASIS, POSITIONS, SPATIAL_C, FREQS, Phi_full, GEO_BANDS, ELECTRODE_XY, REGION_ID,
                        use_age=USE_AGE, use_spatial=USE_SPATIAL, feature_mode=FEATURE_MODE,
                        feat_proj_dim=FEAT_PROJ_DIM, hidden=HIDDEN, d_model=D_MODEL, num_heads=NUM_HEADS,
                        ff_dim=FF_DIM, num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)


def run_epoch(model, loader, criterion, optimizer, scaler, mixup_alpha=0.0):
    train = optimizer is not None
    model.train() if train else model.eval()
    yt, yp = [], []
    for xb, ab, yb in loader:
        xb=xb.to(device,non_blocking=True); ab=ab.to(device,non_blocking=True); yb=yb.to(device,non_blocking=True)
        do_mix = train and mixup_alpha>0 and xb.size(0)>1 and np.random.rand()<0.5
        if do_mix:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(xb.size(0), device=xb.device)
            xb = lam*xb + (1.0-lam)*xb[perm]
            ab = lam*ab + (1.0-lam)*ab[perm]
            yb2 = yb[perm]
        with torch.set_grad_enabled(train):
            if USE_AMP and device.type=="cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out,_ = model(xb,ab)
                    loss = lam*criterion(out,yb)+(1.0-lam)*criterion(out,yb2) if do_mix else criterion(out,yb)
            else:
                out,_ = model(xb,ab)
                loss = lam*criterion(out,yb)+(1.0-lam)*criterion(out,yb2) if do_mix else criterion(out,yb)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_scaler: scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                else: loss.backward(); optimizer.step()
        yt.extend(yb.cpu().numpy()); yp.extend(out.argmax(1).cpu().numpy())
    return f1_score(yt, yp, average="macro", zero_division=0)


def _chunk_probs_once(model, loader):
    model.eval(); probs=[]
    for xb, ab, _ in loader:
        xb=xb.to(device,non_blocking=True); ab=ab.to(device,non_blocking=True)
        if USE_AMP and device.type=="cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype): out,_=model(xb,ab)
        else: out,_=model(xb,ab)
        probs.append(torch.softmax(out.float(),1)[:,1].cpu().numpy())
    return np.concatenate(probs)


def patient_probs(model, indices, tta=None):
    tta = (TTA_N if USE_TTA else 1) if tta is None else tta
    acc = _chunk_probs_once(model, make_loader(indices, augment=False, shuffle=False)); n = 1
    if tta > 1:
        loaderA = make_loader(indices, augment=True, shuffle=False)
        for _ in range(tta-1):
            acc = acc + _chunk_probs_once(model, loaderA); n += 1
    chunk_p = acc / n
    serials = groups[indices]; pat=defaultdict(list)
    for p,s in zip(chunk_p, serials): pat[s].append(p)
    return {k: float(np.mean(v)) for k,v in pat.items()}


def ensemble_probdict(dicts):
    keys = dicts[0].keys()
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


def metrics_from_probdict(d):
    keys=list(d.keys()); pprob=np.array([d[k] for k in keys]); ptrue=np.array([serial2bin[k] for k in keys])
    ppred=(pprob>=0.5).astype(int); tn,fp,fn,tp = confusion_matrix(ptrue,ppred,labels=[0,1]).ravel()
    # v24: AUC por pares usando pprob (score de anormalidad) como ranking -> revela que el AUC
    # binario esta inflado por los casos faciles de demencia y que CN-vs-MCI (deteccion temprana)
    # es la tarea dificil. NaN si el fold no tiene ambas clases del par.
    three = np.array([serial2three[k] for k in keys])
    # AUC on a subset of classes
    def _auc_subset(mask, pos):
        yy = pos[mask]
        if mask.sum() == 0 or len(set(yy.tolist())) < 2: return float("nan")
        return roc_auc_score(yy.astype(int), pprob[mask])
    return {"acc": accuracy_score(ptrue,ppred),
            "f1":  f1_score(ptrue,ppred,zero_division=0),
            "auc": roc_auc_score(ptrue,pprob) if len(set(ptrue))>1 else float("nan"),
            "sens": tp/(tp+fn+1e-8),
            "spec": tn/(tn+fp+1e-8),
            "auc_cn_mci":  _auc_subset((three==0)|(three==1), (three==1)),
            "auc_cn_dem":  _auc_subset((three==0)|(three==2), (three==2)),
            "auc_mci_dem": _auc_subset((three==1)|(three==2), (three==2))}


def evaluate_patient(model, indices):
    return metrics_from_probdict(patient_probs(model, indices))


def eval_epoch_auc(model, loader):
    """Evalúa una época en modo validación y devuelve (F1 macro, AUC) a nivel de ventana.
    A diferencia de run_epoch(..., optimizer=None), también calcula AUC -- la métrica que
    reportamos como principal en el paper -- para poder seleccionar el mejor checkpoint por AUC
    en vez de por F1 macro (antes había un desajuste: se seleccionaba por F1 pero se reportaba AUC)."""
    model.eval()
    yt, yp, yprob = [], [], []
    for xb, ab, yb in loader:
        xb = xb.to(device, non_blocking=True); ab = ab.to(device, non_blocking=True)
        if USE_AMP and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out, _ = model(xb, ab)
        else:
            out, _ = model(xb, ab)
        prob1 = torch.softmax(out.float(), 1)[:, 1]
        yt.extend(yb.numpy()); yp.extend(out.argmax(1).cpu().numpy()); yprob.extend(prob1.cpu().numpy())
    f1 = f1_score(yt, yp, average="macro", zero_division=0)
    auc = roc_auc_score(yt, yprob) if len(set(yt)) > 1 else float("nan")
    return f1, auc


def patient_probs_weighted(model, indices, tta=None, weight_mode="confidence"):
    """Variante de patient_probs que pondera cada ventana por su confianza (|p-0.5|*2) al agregar
    a nivel de paciente, en vez de promediar todas las ventanas por igual. weight_mode='uniform'
    reproduce exactamente el comportamiento original de patient_probs."""
    tta_n = (TTA_N if USE_TTA else 1) if tta is None else tta
    acc = _chunk_probs_once(model, make_loader(indices, augment=False, shuffle=False)); n = 1
    if tta_n > 1:
        loaderA = make_loader(indices, augment=True, shuffle=False)
        for _ in range(tta_n - 1):
            acc = acc + _chunk_probs_once(model, loaderA); n += 1
    chunk_p = acc / n
    serials = groups[indices]
    pat_p, pat_w = defaultdict(list), defaultdict(list)
    for p, s in zip(chunk_p, serials):
        w = abs(p - 0.5) * 2.0 if weight_mode == "confidence" else 1.0
        pat_p[s].append(p); pat_w[s].append(w + 1e-6)
    return {k: float(np.average(pat_p[k], weights=pat_w[k])) for k in pat_p}


def inspect_spatial_gates(model, label=""):
    """Extrae los lambda (uno por cabeza de atención, en cada bloque t1/t2) que ponderan Bspatial
    dentro de los scores de atención (ver SpatialAttention en el Paso 5). Estaban inicializados en
    0. Si tras entrenar siguen cerca de 0, el modelo aprendió a ignorar el sesgo geoestadístico por
    su cuenta -- un resultado válido y reportable en sí mismo, no solo un chequeo de sanidad."""
    for name, block in [("t1", model.t1), ("t2", model.t2)]:
        lam = block.attn.lam.detach().cpu().numpy()
        print(f"  [{label}] {name}.lam por cabeza: {np.round(lam, 4)} "
              f"(media |lam| = {np.abs(lam).mean():.4f})")


def collect_logits(model, indices):
    """Logits crudos (antes de softmax) a nivel de ventana -- entrada necesaria para calibrar la
    temperatura (fit_temperature)."""
    model.eval(); logits, ys = [], []
    for xb, ab, yb in make_loader(indices, augment=False, shuffle=False):
        xb = xb.to(device); ab = ab.to(device)
        out, _ = model(xb, ab)
        logits.append(out.float().cpu()); ys.append(yb)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


def fit_temperature(logits_val, y_val, lr=0.01, iters=200):
    """Temperature scaling (Guo et al., 2017): un único escalar T>0 que recalibra las
    probabilidades softmax sin alterar el ranking (por lo que el AUC no cambia), ajustado en un
    set de validación separado del de entrenamiento. Crítico antes de desplegar el modelo en un
    dominio distinto al de entrenamiento -- ver el colapso de especificidad en la validación
    externa (Paso 13b): con probabilidades sin calibrar, el umbral de 0.5 deja de tener sentido
    fuera del dominio de origen."""
    logits_val_t = torch.as_tensor(logits_val, dtype=torch.float32)
    y_val_t = torch.as_tensor(y_val, dtype=torch.long)
    T = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=lr, max_iter=iters)

    # closure for the LBFGS optimizer
    def _closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits_val_t / T.clamp(min=1e-2), y_val_t)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(T.detach().clamp(min=1e-2))


def make_cosine_warmup(optimizer, warmup_epochs, total_epochs):
    # learning-rate factor per epoch
    def _lr_lambda(ep):
        if ep < warmup_epochs:
            return (ep + 1) / max(1, warmup_epochs)
        prog = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def run_cv(n_splits=N_SPLITS, epochs=CV_EPOCHS, patience=CV_PATIENCE, select_metric="auc",
           verbose_gates=True):
    """select_metric: 'auc' (recomendado -- consistente con la métrica que reportamos en el
    paper) o 'f1' (comportamiento original de v20/v21, se deja disponible por si se quiere
    comparar). Antes el checkpoint y el early stopping se elegían por F1 de validación mientras
    se reportaba AUC como métrica principal -- un desajuste gratuito que esta versión corrige."""
    gkf = GroupKFold(n_splits=n_splits); idx_all = np.arange(len(y)); fold_metrics = []
    fold_ensemble_std = []
    for fold, (trv, test_idx) in enumerate(gkf.split(idx_all, y, groups), 1):
        tr_rel, va_rel = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(trv, groups=groups[trv]))
        tr_idx, val_idx = trv[tr_rel], trv[va_rel]
        assert not (set(groups[tr_idx]) & set(groups[test_idx]))
        cnt = Counter(y[tr_idx].tolist())
        cw = torch.tensor([1.0/cnt.get(c,1) for c in range(NUM_CLASSES)], dtype=torch.float32)
        cw = (cw/cw.sum()*NUM_CLASSES).to(device)
        criterion = lambda out, yb: F.cross_entropy(out, yb, weight=cw)
        member_dicts = []
        for k in range(ENSEMBLE_K):
            torch.manual_seed(1000*fold + k); np.random.seed(1000*fold + k)
            model = build_model()
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            sch = make_cosine_warmup(opt, WARMUP_EPOCHS, epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            trl = make_loader(tr_idx, augment=True, shuffle=True)
            val = make_loader(val_idx, augment=False, shuffle=False)
            best, bad, path = -1.0, 0, f"fold{fold}_psdfunc_m{k}_v22.pt"
            for ep in range(1, epochs+1):
                run_epoch(model, trl, criterion, opt, scaler, mixup_alpha=MIXUP_ALPHA)
                vf1, vauc = eval_epoch_auc(model, val)
                sch.step()
                score = vauc if select_metric == "auc" else vf1
                if score > best + 1e-4:
                    best, bad = score, 0; torch.save(model.state_dict(), path)
                else:
                    bad += 1
                    if bad >= patience: break
            model.load_state_dict(torch.load(path))
            if verbose_gates:
                inspect_spatial_gates(model, label=f"fold{fold}_m{k}")
            member_dicts.append(patient_probs(model, test_idx))
            del model; torch.cuda.empty_cache() if device.type=="cuda" else None
        d = ensemble_probdict(member_dicts) if len(member_dicts) > 1 else member_dicts[0]
        if len(member_dicts) > 1:
            keys = list(d.keys())
            arr = np.array([[md[k2] for k2 in keys] for md in member_dicts])   # [K, n_pacientes]
            fold_ensemble_std.append(float(arr.std(0).mean()))
        m = metrics_from_probdict(d); fold_metrics.append(m)
        print(f"  Fold {fold}: AUC {m['auc']:.4f} | acc {m['acc']:.4f} | F1 {m['f1']:.4f} | "
              f"sens {m['sens']:.4f} | spec {m['spec']:.4f}  "
              f"(ens {ENSEMBLE_K}, TTA {TTA_N if USE_TTA else 1}, test {len(set(groups[test_idx]))} pac.,"
              f" selección por {select_metric}, hasta {epochs} épocas)")
    if fold_ensemble_std:
        print(f"\nDesviación estándar promedio entre miembros del ensamble (incertidumbre interna): "
              f"{np.mean(fold_ensemble_std):.4f}")
    return fold_metrics


def msd(v):
    v = np.asarray(v, float)
    return float(np.nanmean(v)), float(np.nanstd(v))   # v24: nan-aware (AUC por pares puede ser NaN en un fold)


def save_run(name, metrics):
    db = json.load(open(RESULTS_PATH)) if os.path.exists(RESULTS_PATH) else {}
    db[name] = {k: [float(m[k]) for m in metrics] for k in metrics[0].keys()}
    db[name]["_n_splits"] = N_SPLITS
    json.dump(db, open(RESULTS_PATH, "w"), indent=2)
    print(f"Guardado '{name}' ({len(metrics)} folds). Corridas disponibles:", list(db.keys()))


def _msd(v): return f"{np.mean(v):.3f}+-{np.std(v):.3f}"


def build_model_variant(cfg):
    return PSDFuncSTNet(N_BASIS, POSITIONS, SPATIAL_C, FREQS, Phi_full, GEO_BANDS, ELECTRODE_XY, REGION_ID,
                         use_age=USE_AGE, use_spatial=cfg["use_spatial"], feature_mode=FEATURE_MODE,
                         feat_proj_dim=FEAT_PROJ_DIM, hidden=HIDDEN, d_model=cfg["d_model"],
                         num_heads=cfg["num_heads"], ff_dim=FF_DIM, num_classes=NUM_CLASSES,
                         dropout=DROPOUT).to(device)


def run_cv_multiconfig(variants=CONFIG_VARIANTS, n_splits=N_SPLITS, epochs=CV_EPOCHS, patience=CV_PATIENCE):
    """Como run_cv, pero cada 'miembro' del ensamble por fold es UNA variante de arquitectura
    distinta (en vez de la misma arquitectura con distinta semilla), para maximizar la diversidad
    real del ensamble sin el costo de nueve backbones completos."""
    gkf = GroupKFold(n_splits=n_splits); idx_all = np.arange(len(y)); fold_metrics = []
    for fold, (trv, test_idx) in enumerate(gkf.split(idx_all, y, groups), 1):
        tr_rel, va_rel = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(trv, groups=groups[trv]))
        tr_idx, val_idx = trv[tr_rel], trv[va_rel]
        cnt = Counter(y[tr_idx].tolist())
        cw = torch.tensor([1.0/cnt.get(c,1) for c in range(NUM_CLASSES)], dtype=torch.float32)
        cw = (cw/cw.sum()*NUM_CLASSES).to(device)
        criterion = lambda out, yb: F.cross_entropy(out, yb, weight=cw)
        member_dicts = []
        for cfg in variants:
            seed = 2000 * fold + (hash(cfg["name"]) % 997)
            torch.manual_seed(seed); np.random.seed(seed)
            model = build_model_variant(cfg)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            sch = make_cosine_warmup(opt, WARMUP_EPOCHS, epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            trl = make_loader(tr_idx, augment=True, shuffle=True)
            val = make_loader(val_idx, augment=False, shuffle=False)
            best, bad, path = -1.0, 0, f"fold{fold}_{cfg['name']}_v22.pt"
            for ep in range(1, epochs + 1):
                run_epoch(model, trl, criterion, opt, scaler, mixup_alpha=MIXUP_ALPHA)
                _, vauc = eval_epoch_auc(model, val); sch.step()
                if vauc > best + 1e-4:
                    best, bad = vauc, 0; torch.save(model.state_dict(), path)
                else:
                    bad += 1
                    if bad >= patience: break
            model.load_state_dict(torch.load(path))
            member_dicts.append(patient_probs(model, test_idx))
            del model; torch.cuda.empty_cache() if device.type == "cuda" else None
        d = ensemble_probdict(member_dicts)
        m = metrics_from_probdict(d); fold_metrics.append(m)
        print(f"  Fold {fold} (multi-config): AUC {m['auc']:.4f} | acc {m['acc']:.4f} | F1 {m['f1']:.4f} | "
              f"sens {m['sens']:.4f} | spec {m['spec']:.4f}")
    return fold_metrics


def compare_runs(name_a, name_b, metric="auc", alpha=0.05):
    db = json.load(open(RESULTS_PATH))
    if name_a not in db or name_b not in db:
        miss = [n for n in (name_a, name_b) if n not in db]
        print(f"[SKIP] Falta(n) corrida(s): {miss}")
        return None
    a = np.array(db[name_a][metric], float); b = np.array(db[name_b][metric], float)
    if len(a) != len(b):
        print(f"[AVISO] Distinto nº de folds ({len(a)} vs {len(b)}) -- comparación no pareada, usar con cautela.")
        k = min(len(a), len(b)); a, b = a[:k], b[:k]
    k = len(a); d = a - b
    mean_d, s = d.mean(), d.std(ddof=1)
    cohen_d = mean_d / (s + 1e-12)
    t_plain, p_plain = stats.ttest_rel(a, b)
    factor = 1.0/k + 1.0/(k - 1)
    se_corr = np.sqrt((s**2) * factor)
    t_corr = mean_d / (se_corr + 1e-12)
    p_corr = 2 * stats.t.sf(abs(t_corr), df=k - 1)
    tcrit = stats.t.ppf(1 - alpha/2, df=k - 1)
    ci = (mean_d - tcrit*se_corr, mean_d + tcrit*se_corr)
    try: _, p_w = stats.wilcoxon(a, b)
    except Exception: p_w = float("nan")
    print(f"=== {metric.upper()}: '{name_a}'  vs  '{name_b}'   ({k} folds pareados) ===")
    print(f"  {name_a}: {a.mean():.4f} ± {a.std(ddof=1):.4f}")
    print(f"  {name_b}: {b.mean():.4f} ± {b.std(ddof=1):.4f}")
    print(f"  Diferencia media (a−b): {mean_d:+.4f}   | Cohen's d: {cohen_d:+.3f}")
    print(f"  IC 95% de la diferencia (corregido): [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    print(f"  p  t Nadeau-Bengio    : {p_corr:.4f}   <-- el que se reporta")
    print(f"  p  Wilcoxon           : {p_w:.4f}")
    veredicto = "diferencia creíble (IC excluye 0)" if (ci[0] > 0 or ci[1] < 0) else "no concluyente (IC incluye 0)"
    print(f"  Veredicto: {veredicto}")
    return dict(mean_diff=mean_d, ci=ci, p_corrected=p_corr, cohen_d=cohen_d)


def tost_equivalence(name_a, name_b, metric="auc", margin=0.02, alpha=0.05):
    """Prueba de equivalencia TOST con el MISMO SE corregido de Nadeau-Bengio que compare_runs.
    compare_runs responde '¿son distintos?'; esto responde '¿son equivalentes dentro de ±margin?'.
    Equivalencia => se puede AFIRMAR que la diferencia es irrelevante en la práctica."""
    if not os.path.exists(RESULTS_PATH):
        print("[SKIP] No hay cv_results.json todavía."); return None
    db = json.load(open(RESULTS_PATH))
    if name_a not in db or name_b not in db:
        print(f"[SKIP] Falta(n) corrida(s): {[n for n in (name_a,name_b) if n not in db]}"); return None
    a = np.array(db[name_a][metric], float); b = np.array(db[name_b][metric], float)
    k = min(len(a), len(b)); a, b = a[:k], b[:k]
    if k < 2:
        print("[SKIP] Se necesitan >=2 folds pareados."); return None
    d = a - b; mean_d = float(d.mean()); s = float(d.std(ddof=1)); df = k - 1
    se = np.sqrt((s**2) * (1.0/k + 1.0/(k - 1))) + 1e-12          # mismo factor que compare_runs
    t_lo = (mean_d + margin) / se        # H0: diff <= -margin  (rechazar => diff > -margin)
    t_hi = (mean_d - margin) / se        # H0: diff >= +margin  (rechazar => diff < +margin)
    p_lo = float(_st_tost.t.sf(t_lo, df)); p_hi = float(_st_tost.t.cdf(t_hi, df))
    p_tost = max(p_lo, p_hi); equiv = p_tost < alpha
    tcrit = _st_tost.t.ppf(1 - alpha/2, df); ci = (mean_d - tcrit*se, mean_d + tcrit*se)
    print(f"=== TOST {metric.upper()}: '{name_a}' vs '{name_b}'  (margen +/-{margin}, {k} folds) ===")
    print(f"  Diferencia media (a-b): {mean_d:+.4f} | SE corregido: {se:.4f} | IC90%~ [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    print(f"  p(lim inferior)={p_lo:.4f} | p(lim superior)={p_hi:.4f} | p_TOST=max={p_tost:.4f}")
    if equiv:
        print(f"  Veredicto: EQUIVALENTES dentro de +/-{margin} (p_TOST<{alpha}) -- la diferencia es irrelevante en la practica.")
    else:
        print(f"  Veredicto: NO se puede afirmar equivalencia (falta potencia o la diferencia es real).")
    return dict(mean_diff=mean_d, se=se, p_tost=p_tost, equivalent=bool(equiv))


def comparison_table(metrics=("auc", "auc_cn_mci", "auc_cn_dem", "auc_mci_dem", "acc", "f1", "sens", "spec"),
                     sort_by="auc"):
    if not os.path.exists(RESULTS_PATH):
        print("[SKIP] No hay cv_results.json todavía (corre el Paso 7/8)."); return None
    db = json.load(open(RESULTS_PATH))
    rows = []
    for name, d in db.items():
        row = {"modelo": name, "folds": int(d.get("_n_splits", len(d.get("auc", []))))}
        for mt in metrics:
            if mt in d and len(d[mt]):
                mu, sd = _msd(d[mt]); row[mt] = f"{mu:.3f}\u00b1{sd:.3f}"; row["_" + mt] = mu; row["_sd_" + mt] = sd
            else:
                row[mt] = "\u2014"; row["_" + mt] = np.nan; row["_sd_" + mt] = np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    if "_" + sort_by in df.columns:
        df = df.sort_values("_" + sort_by, ascending=False, na_position="last")
    show = ["modelo", "folds"] + [m for m in metrics if m in df.columns]
    df_show = df[show].reset_index(drop=True)
    try:
        from IPython.display import display; display(df_show)
    except Exception:
        print(df_show.to_string(index=False))
    return df


def run_ablation(feature_mode, use_spatial, star=False):
    """Fija FEATURE_MODE/USE_SPATIAL (globales que lee build_model), recalcula EXP_NAME, corre run_cv
    y guarda con save_run. Si star=True, copia los checkpoints a Drive para el Paso 13c."""
    global FEATURE_MODE, USE_SPATIAL, EXP_NAME, metrics
    FEATURE_MODE, USE_SPATIAL = feature_mode, use_spatial
    EXP_NAME = (f"psdfunc_win{WIN_SEC:g}s_age{'on' if USE_AGE else 'off'}_feat{FEATURE_MODE}_"
                f"spatial{'on' if USE_SPATIAL else 'off'}_tta{TTA_N if USE_TTA else 0}_ens{ENSEMBLE_K}")
    print(f"\n===== ABLACIÓN: {EXP_NAME} =====")
    m = run_cv()
    save_run(EXP_NAME, m)
    # resumen compacto (nan-aware)
    for k in ("auc", "auc_cn_mci", "auc_cn_dem", "auc_mci_dem", "acc", "f1", "sens", "spec"):
        if k in m[0]:
            v = np.array([mm[k] for mm in m], float)
            print(f"   {k:11s}: {np.nanmean(v):.4f} +/- {np.nanstd(v):.4f}")
    if star:
        import shutil, glob, os
        dst = os.path.join(CACHE_DIR, "checkpoints_estrella")
        os.makedirs(dst, exist_ok=True)
        n = 0
        for f in glob.glob("fold*_psdfunc_m*_v22.pt"):
            shutil.copy(f, dst); n += 1
        print(f"   [estrella] {n} checkpoints copiados a {dst} (para el Paso 13c)")
    metrics = m
    return m


def patient_bandpower(idxs):
    seg = PSD_LINEAR[idxs]                              # [n,19,n_freq]
    total = seg.sum(-1) + 1e-12                          # [n,19]
    bands = []
    for (lo,hi) in GEO_BANDS.values():
        m = (FREQS>=lo)&(FREQS<hi); bands.append(seg[...,m].sum(-1)/total)  # [n,19]
    feat = np.concatenate(bands, axis=1)                  # [n, n_bandas*19]
    return feat.mean(0)                                   # promedio de trozos -> 1 vector por paciente


def ml_metrics(yt, prob):
    pred=(prob>=0.5).astype(int); tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
    return {"acc":accuracy_score(yt,pred),"f1":f1_score(yt,pred,zero_division=0),
            "auc":roc_auc_score(yt,prob) if len(set(yt))>1 else float("nan"),
            "sens":tp/(tp+fn+1e-8), "spec":tn/(tn+fp+1e-8)}


def bandprofile_batches(idxs, bs=256):
    out = []
    for i in range(0, len(idxs), bs):
        z = torch.from_numpy(COEF[idxs[i:i+bs]]).float().to(device)
        out.append(desc_interp(z).cpu().numpy())
    return np.concatenate(out, 0)          # [n, n_bands*5]


def cliffs_delta(a, b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    return float(np.sign(a[:,None]-b[None,:]).sum())/(len(a)*len(b))


def bh_fdr(p):
    p=np.asarray(p,float); n=len(p); o=np.argsort(p); r=p[o]
    q=np.minimum.accumulate((r*n/np.arange(1,n+1))[::-1])[::-1]
    out=np.empty(n); out[o]=np.clip(q,0,1); return out


def _residualize_age(v, age):
    """Residuos de v tras regresar linealmente sobre la edad (elimina el efecto lineal de edad)."""
    A = np.column_stack([np.ones_like(age), age])
    beta, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ beta


def _cliff_imp(v, lab3):          # Cliff delta Normal (0) vs Deteriorado (>0)
    return cliffs_delta(v[lab3 == 0], v[lab3 > 0])


def _build_topomap_info():
    """MNE Info object with the REAL 10-20 standard montage positions (same renaming trick
    T3/T4/T5/T6/FZ/CZ/PZ -> T7/T8/P7/P8/Fz/Cz/Pz already used by _ica_fit_and_label in Step 1,
    since standard_1020 only recognizes the modern names). Uses mne.viz.plot_topomap directly
    (co-advisor's recommendation) instead of a griddata interpolation over approximate XY
    coordinates -- avoids peripheral distortion and interpolation artifacts over few, sparse
    points."""
    info = mne.create_info(ch_names=CANONICAL, sfreq=TARGET_SFREQ, ch_types="eeg")
    info.rename_channels(_MODERN_MONTAGE_MAP)
    info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
    info.rename_channels({v: k for k, v in _MODERN_MONTAGE_MAP.items()})
    return info


def topomap(ax, values, title, cmap="RdBu_r", colorbar=True, vlim=None):
    """Contorno de cabeza AJUSTADO al campo de color: se plotea sobre la proyección 2-D real
    (POS2D) con una esfera de radio 1.05 que abraza los electrodos, y la interpolación se recorta
    al contorno (extrapolate='head'). Así el borde coloreado coincide con el círculo de la cabeza
    y los sensores quedan repartidos, no apiñados al centro."""
    im, _ = mne.viz.plot_topomap(values, POS2D, axes=ax, show=False, cmap=cmap,
                                 contours=6, sensors=True, outlines="head",
                                 extrapolate="head", sphere=(0.0, 0.0, 0.0, 1.05), vlim=vlim)
    ax.set_title(title, fontsize=10)
    if colorbar:
        plt.colorbar(im, ax=ax, shrink=0.75, pad=0.05)
    return im


def channel_semivariance(coef_stack, W):
    acc = np.zeros(N_CH)
    for Z in coef_stack:
        Q = np.einsum('ik,kl,il->i', Z, W, Z)
        Cross = Z @ W @ Z.T
        D2 = np.clip(Q[:,None] + Q[None,:] - 2*Cross, 0, None)
        np.fill_diagonal(D2, 0.0)
        acc += 0.5*D2.sum(1)/(N_CH-1)
    return acc/len(coef_stack)


def _pagerank(A, d=0.85, iters=300):
    """PageRank de la matriz de atención: importancia = cuánto es ATENDIDO cada canal."""
    M = A / (A.sum(1, keepdims=True) + 1e-12)        # fila-estocástica
    n = A.shape[0]; r = np.ones(n) / n
    for _ in range(iters):
        r = (1 - d) / n + d * (M.T @ r)
    return r / r.sum()


def _attention_matrix(model, indices, max_batches=25):
    """Matriz de atención media [19x19] del bloque t2 sobre una muestra de ventanas reales."""
    model.eval(); acc = np.zeros((N_CH, N_CH)); n = 0
    for bi, (xb, ab, yb) in enumerate(make_loader(indices, augment=False, shuffle=False)):
        if bi >= max_batches: break
        _, a = model(xb.to(device), ab.to(device))    # [B, heads, 19, 19]
        acc += a.mean(dim=(0, 1)).cpu().numpy(); n += 1
    return acc / max(n, 1)


def _mantel(A, Bm, n_perm=2000, seed=0):
    """Test de Mantel: Spearman sobre la off-diagonal + permutación conjunta de filas/columnas."""
    iu = np.triu_indices(A.shape[0], 1); b = Bm[iu]
    r_obs = spearmanr(A[iu], b).correlation
    rng = np.random.default_rng(seed); n = A.shape[0]; ge = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        if abs(spearmanr(A[np.ix_(p, p)][iu], b).correlation) >= abs(r_obs): ge += 1
    return float(r_obs), (ge + 1) / (n_perm + 1)


def _pick_reorder_external(raw, canonical):
    """Empareja canales por nombre, tolerando MAYUS/minus Y la nomenclatura moderna 10-20
    (T7/T8/P7/P8/Fz/Cz/Pz) que usan la mayoria de datasets BIDS/EEGLAB en vez de los nombres
    clasicos (T3/T4/T5/T6/FZ/CZ/PZ) que trae CAUEEG -- mismo mapeo que ya usa _ica_fit_and_label
    en el Paso 1 para el montaje interno."""
    lower = {ch.lower().replace(".", ""): ch for ch in raw.ch_names}
    order, ok = [], True
    for c in canonical:
        candidates = [c, _MODERN_MONTAGE_MAP.get(c, c)]
        found = next((cand.lower() for cand in candidates if cand.lower() in lower), None)
        if found is None: ok = False; break
        order.append(lower[found])
    if not ok: return None
    raw.pick(order); raw.reorder_channels(order)
    return raw


def _external_subject_to_windows_psd(set_path, sid):
    """Un .set (ya preprocesado por los autores de ds004504) -> PSD por ventana de 4s, MISMOS
    parametros multitaper que el pipeline interno (Paso CONFIG). No aplica ICA propia (los
    derivatives de ds004504 ya vienen limpios); si usas los datos crudos (EXTERNAL_USE_DERIVATIVES
    =False), considera aplicar la misma limpieza ICA del Paso 1 antes de llamar a esta funcion."""
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
    raw = _pick_reorder_external(raw, CANONICAL)
    if raw is None or len(raw.ch_names) != N_CH:
        return None
    raw.filter(l_freq=FILTER_L_FREQ, h_freq=FILTER_H_FREQ, verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")
    raw.resample(TARGET_SFREQ, verbose="ERROR")
    data = raw.get_data()                                   # [19, T], voltios
    win_samples = int(round(WIN_SEC * TARGET_SFREQ))
    n_win = data.shape[1] // win_samples
    if n_win == 0: return None
    epochs = np.stack([data[:, w*win_samples:(w+1)*win_samples] for w in range(n_win)], 0)
    epochs, _ = _reject_bad_epochs(list(epochs))
    if not epochs: return None
    epochs_arr = np.stack(epochs, 0)
    psd_win, freqs_ext = _epochs_to_psd_per_window(epochs_arr, sfreq=TARGET_SFREQ)
    return psd_win, freqs_ext


def load_external_psd():
    sub = "derivatives" if EXTERNAL_USE_DERIVATIVES else ""
    paths = sorted(glob.glob(os.path.join(EXTERNAL_DS_ROOT, sub, "sub-*", "eeg", "*.set")))
    X_list, y_list, g_list, age_list = [], [], [], []
    freqs_ext_ref = None
    for p in paths:
        sid = [x for x in p.split(os.sep) if x.startswith("sub-")][0]
        if grp_ext.get(sid) not in BIN_EXT:
            continue
        r = _external_subject_to_windows_psd(p, sid)
        if r is None:
            continue
        psd_win, freqs_ext = r
        if freqs_ext.shape != FREQS.shape or not np.allclose(freqs_ext, FREQS, atol=1e-3):
            print(f"  [AVISO] {sid}: grid de frecuencias distinto al interno -- se omite "
                  f"(revisa TARGET_SFREQ/FMIN/FMAX, deben coincidir EXACTO con el Paso CONFIG)")
            continue
        X_list.append(psd_win)
        y_list.append(np.full(psd_win.shape[0], BIN_EXT[grp_ext[sid]], dtype=np.int64))
        g_list.append(np.full(psd_win.shape[0], sid))
        age_list.append(np.full(psd_win.shape[0], float(age_ext.get(sid, 70.0)), dtype=np.float32))
        freqs_ext_ref = freqs_ext
    assert X_list, "no se cargó ningún sujeto externo -- revisa EXTERNAL_DS_ROOT / participants.tsv"
    Xe = np.concatenate(X_list, 0).astype(np.float32)
    ye = np.concatenate(y_list, 0)
    ge = np.concatenate(g_list, 0)
    age_e_raw = np.concatenate(age_list, 0)
    return Xe, ye, ge, age_e_raw


def _combat_reference_batch(Y_ref, X_ref, Y_tgt, X_tgt, eps=1e-8):
    """Y_ref/Y_tgt: [n_muestras, n_features] (referencia=interno, objetivo=externo).
    X_ref/X_tgt: [n_muestras, n_covariables] (aquí: solo edad normalizada, sin columna de
    intercepto -- el intercepto se absorbe en alpha_g). Devuelve Y_tgt armonizado a la escala de
    Y_ref; Y_ref NUNCA se modifica (el modelo ya fue entrenado sobre su distribución original)."""
    n_feat = Y_ref.shape[1]
    Xd_ref = np.concatenate([np.ones((len(X_ref), 1)), X_ref], axis=1)   # [n_ref, 1+ncov]
    Xd_tgt = np.concatenate([np.ones((len(X_tgt), 1)), X_tgt], axis=1)
    alpha = np.zeros((n_feat, Xd_ref.shape[1]))
    sigma_g = np.zeros(n_feat)
    for g in range(n_feat):
        beta_g, *_ = np.linalg.lstsq(Xd_ref, Y_ref[:, g], rcond=None)
        alpha[g] = beta_g
        resid = Y_ref[:, g] - Xd_ref @ beta_g
        sigma_g[g] = resid.std() + eps

    pred_ref = Xd_ref @ alpha.T
    Z_ref = (Y_ref - pred_ref) / sigma_g[None, :]
    pred_tgt = Xd_tgt @ alpha.T
    Z_tgt = (Y_tgt - pred_tgt) / sigma_g[None, :]

    # Parámetros crudos de efecto de batch (por feature) sobre los datos estandarizados.
    gamma_hat = Z_tgt.mean(0)
    delta2_hat = Z_tgt.var(0) + eps

    # Hiperparámetros de los priors (método de momentos), Bayes empírico à la Johnson et al. (2007).
    gamma_bar, tau2 = gamma_hat.mean(), gamma_hat.var() + eps
    m_d, v_d = delta2_hat.mean(), delta2_hat.var() + eps
    lam_d = (2 * v_d + m_d ** 2) / v_d
    th_d = (m_d ** 3 + m_d * v_d) / v_d

    gamma_star, delta2_star = gamma_hat.copy(), delta2_hat.copy()
    n_tgt = len(X_tgt)
    for _ in range(30):
        gamma_star = (n_tgt * tau2 * gamma_hat + delta2_star * gamma_bar) / (n_tgt * tau2 + delta2_star)
        ss = ((Z_tgt - gamma_star[None, :]) ** 2).sum(0)
        delta2_star = (0.5 * ss + th_d) / (n_tgt / 2 + lam_d - 1)

    Z_tgt_adj = (Z_tgt - gamma_star[None, :]) / np.sqrt(np.clip(delta2_star, eps, None))[None, :]
    Y_tgt_combat = Z_tgt_adj * sigma_g[None, :] + pred_tgt
    return Y_tgt_combat.astype(np.float32)


def evaluate_external_ensemble(models, temperatures, COEF_ext_eval, ye, ge, age_e, bs=256, label=""):
    """Promedia las probabilidades (ya calibradas por temperatura) de varios modelos finales, y
    reporta también la desviación estándar entre miembros por paciente como medida de
    incertidumbre -- un clínico puede decidir distinto ante 'probable impaired, alta confianza'
    frente a 'probable impaired, baja confianza'."""
    all_member_p = []
    for model, T in zip(models, temperatures):
        model.eval(); probs = []
        for i in range(0, len(COEF_ext_eval), bs):
            zb = torch.from_numpy(COEF_ext_eval[i:i+bs]).float().to(device)
            ab = torch.from_numpy(age_e[i:i+bs]).float().to(device)
            if USE_AMP and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out, _ = model(zb, ab)
            else:
                out, _ = model(zb, ab)
            probs.append(torch.softmax(out.float() / T, 1)[:, 1].cpu().numpy())
        all_member_p.append(np.concatenate(probs))
    chunk_p = np.mean(all_member_p, axis=0)
    chunk_p_std = np.std(all_member_p, axis=0)
    df = pd.DataFrame({"g": ge, "p": chunk_p, "p_std": chunk_p_std, "y": ye}).groupby("g").agg(
        {"p": "mean", "p_std": "mean", "y": "first"})
    pr = (df.p.values >= 0.5).astype(int)
    tp = int(((pr==1)&(df.y.values==1)).sum()); tn = int(((pr==0)&(df.y.values==0)).sum())
    fp = int(((pr==1)&(df.y.values==0)).sum()); fn = int(((pr==0)&(df.y.values==1)).sum())
    auc  = roc_auc_score(df.y, df.p) if len(set(df.y)) > 1 else float("nan")
    sens = tp/(tp+fn+1e-8); spec = tn/(tn+fp+1e-8); acc_ = (tp+tn)/len(df)
    print(f"EXTERNO {label} | AUC: {auc:.4f} | acc: {acc_:.4f} | sens: {sens:.4f} | "
          f"spec: {spec:.4f} | pacientes: {len(df)} | incertidumbre media (std entre miembros): "
          f"{df.p_std.mean():.4f}")
    return df, dict(auc=auc, acc=acc_, sens=sens, spec=spec, n=len(df), unc=float(df.p_std.mean()))


class PSDFuncSTNet_BandTokens(nn.Module):
    """Variante con tokens banda×canal (Cambio 1)."""
    # constructor
    def __init__(s, n_basis_band, n_ch, n_bands, spatial_C, use_age=True, use_spatial=True,
                 hidden=32, d_model=128, num_heads=4, ff_dim=256, num_classes=2, dropout=0.4,
                 band_cross_discount=0.3):
        super().__init__()
        s.use_age, s.n_ch, s.n_bands = use_age, n_ch, n_bands
        n_tok = n_ch * n_bands
        s.enc = nn.Sequential(nn.LayerNorm(n_basis_band), nn.Linear(n_basis_band, hidden), nn.GELU())
        s.band_embed = nn.Embedding(n_bands, hidden)
        s.tok = nn.Sequential(nn.Linear(hidden, d_model), nn.LayerNorm(d_model), nn.ReLU(), nn.Dropout(dropout))
        Bspatial_full = np.zeros((n_tok, n_tok), dtype=np.float32)
        for bi in range(n_bands):
            for bj in range(n_bands):
                block = spatial_C.copy() if bi == bj else spatial_C * band_cross_discount
                Bspatial_full[bi*n_ch:(bi+1)*n_ch, bj*n_ch:(bj+1)*n_ch] = block
        s.register_buffer("Bspatial", torch.from_numpy(Bspatial_full))
        s.t1 = SpatialTransformerBlock(d_model, num_heads, ff_dim, dropout, use_spatial)
        s.t2 = SpatialTransformerBlock(d_model, num_heads, ff_dim, dropout, use_spatial)
        s.ap = nn.AdaptiveAvgPool1d(1); s.mp = nn.AdaptiveMaxPool1d(1)
        inf = d_model * 2 + (1 if use_age else 0)
        s.head = nn.Linear(inf, num_classes)

    # forward of the band x channel variant
    def forward(s, coef_band, age):   # coef_band: [B, n_ch, n_bands, n_basis_band]
        B = coef_band.shape[0]
        x = coef_band.permute(0, 2, 1, 3).reshape(B, s.n_bands * s.n_ch, -1)   # orden: banda, canal
        h = s.enc(x)
        band_ids = torch.arange(s.n_bands, device=x.device).repeat_interleave(s.n_ch)
        h = h + s.band_embed(band_ids)[None, :, :]
        h = s.tok(h)
        h, _ = s.t1(h, s.Bspatial); h, a = s.t2(h, s.Bspatial)
        ht = h.transpose(1, 2)
        feat = torch.cat([s.ap(ht).squeeze(-1), s.mp(ht).squeeze(-1)], 1)
        if s.use_age: feat = torch.cat([feat, age.unsqueeze(1)], 1)
        return s.head(feat), a


def build_model_bandtokens():
    return PSDFuncSTNet_BandTokens(N_BASIS_BAND, N_CH, N_BANDS, SPATIAL_C, use_age=USE_AGE,
                                    use_spatial=USE_SPATIAL, hidden=HIDDEN, d_model=D_MODEL,
                                    num_heads=NUM_HEADS, ff_dim=FF_DIM, num_classes=NUM_CLASSES,
                                    dropout=DROPOUT).to(device)


class CachedFuncDatasetBand(Dataset):
    # constructor
    def __init__(self, COEF_BAND, y, ages, indices, augment=False):
        self.COEF_BAND, self.y, self.ages, self.idx, self.augment = COEF_BAND, y, ages, indices, augment
    # number of samples in the dataset
    def __len__(self): return len(self.idx)
    # return one sample from the dataset
    def __getitem__(self, i):
        j = self.idx[i]; z = np.array(self.COEF_BAND[j], dtype=np.float32)   # [n_ch, n_bands, n_basis_band]
        if self.augment: z = augment_coef_band(z)
        return torch.from_numpy(z).float(), torch.tensor(self.ages[j]).float(), int(self.y[j])


def augment_coef_band(z):
    """Misma filosofía que augment_coef: jitter gaussiano + dropout de canal (igual en todas las
    bandas de ese canal, simulando un electrodo ruidoso/desconectado real) + mezcla leve entre
    bandas vecinas."""
    s = AUG_STRENGTH
    if np.random.rand() < 0.7:
        z = z + np.random.randn(*z.shape).astype(np.float32) * (z.std() + 1e-6) * 0.05 * s
    if np.random.rand() < 0.3:
        ch = np.random.choice(N_CH, np.random.randint(1, 3), replace=False)
        z[ch] = 0.0
    if np.random.rand() < 0.3:
        shift = np.roll(z, 1, axis=1)
        lam_mix = np.random.uniform(0.0, 0.15) * s
        z = (1 - lam_mix) * z + lam_mix * shift
    return z


def make_loader_band(indices, augment, shuffle):
    ds = CachedFuncDatasetBand(COEF_BAND, y, ages, indices, augment=augment)
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=NUM_WORKERS,
                       pin_memory=True, persistent_workers=NUM_WORKERS > 0)


def patient_probs_band(model, indices, tta=None):
    tta_n = (TTA_N if USE_TTA else 1) if tta is None else tta
    acc = _chunk_probs_once(model, make_loader_band(indices, augment=False, shuffle=False)); n = 1
    if tta_n > 1:
        loaderA = make_loader_band(indices, augment=True, shuffle=False)
        for _ in range(tta_n - 1):
            acc = acc + _chunk_probs_once(model, loaderA); n += 1
    chunk_p = acc / n
    serials = groups[indices]; pat = defaultdict(list)
    for p, s_ in zip(chunk_p, serials): pat[s_].append(p)
    return {k: float(np.mean(v)) for k, v in pat.items()}


def run_cv_bandtokens(n_splits=N_SPLITS, epochs=CV_EPOCHS, patience=CV_PATIENCE):
    gkf = GroupKFold(n_splits=n_splits); idx_all = np.arange(len(y)); fold_metrics = []
    for fold, (trv, test_idx) in enumerate(gkf.split(idx_all, y, groups), 1):
        tr_rel, va_rel = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(trv, groups=groups[trv]))
        tr_idx, val_idx = trv[tr_rel], trv[va_rel]
        cnt = Counter(y[tr_idx].tolist())
        cw = torch.tensor([1.0/cnt.get(c, 1) for c in range(NUM_CLASSES)], dtype=torch.float32)
        cw = (cw/cw.sum()*NUM_CLASSES).to(device)
        criterion = lambda out, yb: F.cross_entropy(out, yb, weight=cw)
        member_dicts = []
        for k in range(ENSEMBLE_K):
            torch.manual_seed(3000*fold + k); np.random.seed(3000*fold + k)
            model = build_model_bandtokens()
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            sch = make_cosine_warmup(opt, WARMUP_EPOCHS, epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            trl = make_loader_band(tr_idx, augment=True, shuffle=True)
            val = make_loader_band(val_idx, augment=False, shuffle=False)
            best, bad, path = -1.0, 0, f"fold{fold}_bandtok_m{k}_v23.pt"
            for ep in range(1, epochs + 1):
                run_epoch(model, trl, criterion, opt, scaler, mixup_alpha=MIXUP_ALPHA)
                _, vauc = eval_epoch_auc(model, val); sch.step()
                if vauc > best + 1e-4:
                    best, bad = vauc, 0; torch.save(model.state_dict(), path)
                else:
                    bad += 1
                    if bad >= patience: break
            model.load_state_dict(torch.load(path))
            member_dicts.append(patient_probs_band(model, test_idx))
            del model; torch.cuda.empty_cache() if device.type == "cuda" else None
        d = ensemble_probdict(member_dicts) if len(member_dicts) > 1 else member_dicts[0]
        m = metrics_from_probdict(d); fold_metrics.append(m)
        print(f"  Fold {fold} (banda×canal): AUC {m['auc']:.4f} | acc {m['acc']:.4f} | F1 {m['f1']:.4f} | "
              f"sens {m['sens']:.4f} | spec {m['spec']:.4f}")
    return fold_metrics


def build_temporal_chunks(COEF, groups, y, ages, t_len=T_LEN, stride=1):
    """Agrupa ventanas consecutivas del MISMO sujeto (respetando el orden ya preservado en COEF/
    groups desde el Paso 1-2) en chunks de longitud t_len."""
    chunk_starts = []
    n = len(groups); i = 0
    while i < n:
        j = i
        while j < n and groups[j] == groups[i]:
            j += 1
        for start in range(i, j - t_len + 1, stride):
            chunk_starts.append(start)
        i = j
    chunk_starts = np.array(chunk_starts, dtype=np.int64)
    assert len(chunk_starts) > 0, (
        f"no se formó ningún chunk de longitud {t_len} -- ¿algún sujeto tiene menos de {t_len} "
        f"ventanas? Baja T_LEN o revisa el Paso 1-2.")
    COEF_SEQ = np.stack([COEF[s:s+t_len] for s in chunk_starts], axis=0)   # [n_chunks, t_len, n_ch, n_basis]
    y_seq = y[chunk_starts + t_len - 1]
    groups_seq = groups[chunk_starts]
    ages_seq = ages[chunk_starts]
    return COEF_SEQ, y_seq, groups_seq, ages_seq


class PSDFuncSTNet_TemporalChunks(nn.Module):
    """Variante con tokens canal×tiempo (Cambio 2): agrupa T_LEN ventanas consecutivas para darle
    a la atención dinámica temporal real que modelar, acercando el diseño al channel-wise
    transformer de STCWTNet (Liu et al., 2026), sin reprocesar los EDF crudos."""
    # constructor
    def __init__(s, n_basis, n_ch, t_len, spatial_C, use_age=True, use_spatial=True,
                 hidden=32, d_model=128, num_heads=4, ff_dim=256, num_classes=2, dropout=0.4,
                 time_cross_discount=0.5):
        super().__init__()
        s.use_age, s.n_ch, s.t_len = use_age, n_ch, t_len
        n_tok = n_ch * t_len
        s.enc = nn.Sequential(nn.LayerNorm(n_basis), nn.Linear(n_basis, hidden), nn.GELU())
        s.time_embed = nn.Embedding(t_len, hidden)
        s.tok = nn.Sequential(nn.Linear(hidden, d_model), nn.LayerNorm(d_model), nn.ReLU(), nn.Dropout(dropout))
        Bspatial_full = np.zeros((n_tok, n_tok), dtype=np.float32)
        for ti in range(t_len):
            for tj in range(t_len):
                block = spatial_C.copy() if ti == tj else spatial_C * time_cross_discount
                Bspatial_full[ti*n_ch:(ti+1)*n_ch, tj*n_ch:(tj+1)*n_ch] = block
        s.register_buffer("Bspatial", torch.from_numpy(Bspatial_full))
        s.t1 = SpatialTransformerBlock(d_model, num_heads, ff_dim, dropout, use_spatial)
        s.t2 = SpatialTransformerBlock(d_model, num_heads, ff_dim, dropout, use_spatial)
        s.ap = nn.AdaptiveAvgPool1d(1); s.mp = nn.AdaptiveMaxPool1d(1)
        inf = d_model * 2 + (1 if use_age else 0)
        s.head = nn.Linear(inf, num_classes)

    # forward of the channel x time variant
    def forward(s, coef_seq, age):   # coef_seq: [B, t_len, n_ch, n_basis]
        B = coef_seq.shape[0]
        x = coef_seq.reshape(B, s.t_len * s.n_ch, -1)
        h = s.enc(x)
        time_ids = torch.arange(s.t_len, device=x.device).repeat_interleave(s.n_ch)
        h = h + s.time_embed(time_ids)[None, :, :]
        h = s.tok(h)
        h, _ = s.t1(h, s.Bspatial); h, a = s.t2(h, s.Bspatial)
        ht = h.transpose(1, 2)
        feat = torch.cat([s.ap(ht).squeeze(-1), s.mp(ht).squeeze(-1)], 1)
        if s.use_age: feat = torch.cat([feat, age.unsqueeze(1)], 1)
        return s.head(feat), a


def build_model_temporal():
    return PSDFuncSTNet_TemporalChunks(N_BASIS, N_CH, T_LEN, SPATIAL_C, use_age=USE_AGE,
                                        use_spatial=USE_SPATIAL, hidden=HIDDEN, d_model=D_MODEL,
                                        num_heads=NUM_HEADS, ff_dim=FF_DIM, num_classes=NUM_CLASSES,
                                        dropout=DROPOUT).to(device)


class CachedFuncDatasetSeq(Dataset):
    # constructor
    def __init__(self, COEF_SEQ, y_seq, ages_seq, indices, augment=False):
        self.COEF_SEQ, self.y, self.ages, self.idx, self.augment = COEF_SEQ, y_seq, ages_seq, indices, augment
    # number of samples in the dataset
    def __len__(self): return len(self.idx)
    # return one sample from the dataset
    def __getitem__(self, i):
        j = self.idx[i]; z = np.array(self.COEF_SEQ[j], dtype=np.float32)   # [t_len, n_ch, n_basis]
        if self.augment:
            for t in range(z.shape[0]):
                z[t] = augment_coef(z[t])
        return torch.from_numpy(z).float(), torch.tensor(self.ages[j]).float(), int(self.y[j])


def make_loader_seq(indices, augment, shuffle):
    ds = CachedFuncDatasetSeq(COEF_SEQ, y_seq, ages_seq, indices, augment=augment)
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=NUM_WORKERS,
                       pin_memory=True, persistent_workers=NUM_WORKERS > 0)


def patient_probs_seq(model, indices, tta=None):
    tta_n = (TTA_N if USE_TTA else 1) if tta is None else tta
    acc = _chunk_probs_once(model, make_loader_seq(indices, augment=False, shuffle=False)); n = 1
    if tta_n > 1:
        loaderA = make_loader_seq(indices, augment=True, shuffle=False)
        for _ in range(tta_n - 1):
            acc = acc + _chunk_probs_once(model, loaderA); n += 1
    chunk_p = acc / n
    serials = groups_seq[indices]; pat = defaultdict(list)
    for p, s_ in zip(chunk_p, serials): pat[s_].append(p)
    return {k: float(np.mean(v)) for k, v in pat.items()}


def run_cv_temporal(n_splits=N_SPLITS, epochs=CV_EPOCHS, patience=CV_PATIENCE):
    gkf = GroupKFold(n_splits=n_splits); idx_all = np.arange(len(y_seq)); fold_metrics = []
    for fold, (trv, test_idx) in enumerate(gkf.split(idx_all, y_seq, groups_seq), 1):
        tr_rel, va_rel = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(trv, groups=groups_seq[trv]))
        tr_idx, val_idx = trv[tr_rel], trv[va_rel]
        cnt = Counter(y_seq[tr_idx].tolist())
        cw = torch.tensor([1.0/cnt.get(c, 1) for c in range(NUM_CLASSES)], dtype=torch.float32)
        cw = (cw/cw.sum()*NUM_CLASSES).to(device)
        criterion = lambda out, yb: F.cross_entropy(out, yb, weight=cw)
        member_dicts = []
        for k in range(ENSEMBLE_K):
            torch.manual_seed(4000*fold + k); np.random.seed(4000*fold + k)
            model = build_model_temporal()
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            sch = make_cosine_warmup(opt, WARMUP_EPOCHS, epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            trl = make_loader_seq(tr_idx, augment=True, shuffle=True)
            val = make_loader_seq(val_idx, augment=False, shuffle=False)
            best, bad, path = -1.0, 0, f"fold{fold}_temporal_m{k}_v23.pt"
            for ep in range(1, epochs + 1):
                run_epoch(model, trl, criterion, opt, scaler, mixup_alpha=MIXUP_ALPHA)
                _, vauc = eval_epoch_auc(model, val); sch.step()
                if vauc > best + 1e-4:
                    best, bad = vauc, 0; torch.save(model.state_dict(), path)
                else:
                    bad += 1
                    if bad >= patience: break
            model.load_state_dict(torch.load(path))
            member_dicts.append(patient_probs_seq(model, test_idx))
            del model; torch.cuda.empty_cache() if device.type == "cuda" else None
        d = ensemble_probdict(member_dicts) if len(member_dicts) > 1 else member_dicts[0]
        m = metrics_from_probdict(d); fold_metrics.append(m)
        print(f"  Fold {fold} (temporal T={T_LEN}): AUC {m['auc']:.4f} | acc {m['acc']:.4f} | F1 {m['f1']:.4f} | "
              f"sens {m['sens']:.4f} | spec {m['spec']:.4f}")
    return fold_metrics


def extract_window_features(model, coef, age):
    """Replica el forward de PSDFuncSTNet hasta ANTES del head de clasificación (la misma `feat`
    que usa self.head), sin modificar la clase del modelo ya entrenado."""
    h = model.enc(coef)
    h = model.map(h); h = model.sf(h); h = model.un(h)
    h = model.tok(h)
    h, _ = model.t1(h, model.Bspatial); h, _ = model.t2(h, model.Bspatial)
    ht = h.transpose(1, 2)
    feat = torch.cat([model.ap(ht).squeeze(-1), model.mp(ht).squeeze(-1)], 1)
    if model.use_age: feat = torch.cat([feat, age.unsqueeze(1)], 1)
    if model.fmode in ("geo", "conn"): feat = torch.cat([feat, model.desc_proj(model.desc(coef))], 1)
    return feat  # [B, inf]


class WindowAttentionPool(nn.Module):
    """Pooling ventana->paciente APRENDIDO, en vez del promedio post-hoc. Recibe las features
    congeladas de TODAS las ventanas de un paciente (zero-padded) y aprende qué ventanas pesan
    más antes de clasificar a nivel de paciente."""
    # constructor
    def __init__(self, feat_dim, hidden=32, num_classes=2, dropout=0.3):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(feat_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, num_classes))

    # combine the patient's windows weighted by attention
    def forward(self, feats, mask):
        # feats: [B, W_max, feat_dim] (zero-padded) ; mask: [B, W_max] (1=real, 0=padding)
        scores = self.score(feats).squeeze(-1)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (feats * w).sum(1)
        return self.head(pooled), w.squeeze(-1)


def build_patient_feature_bank(model, indices, use_band=False, use_seq=False, bs=256):
    """Extrae features por ventana (congeladas) de TODAS las ventanas en `indices`, agrupadas por
    paciente, en un tensor denso [n_pacientes, W_max, feat_dim] con zero-padding + máscara."""
    if use_seq:
        loader = make_loader_seq(indices, augment=False, shuffle=False); serials_all = groups_seq[indices]
    elif use_band:
        loader = make_loader_band(indices, augment=False, shuffle=False); serials_all = groups[indices]
    else:
        loader = make_loader(indices, augment=False, shuffle=False); serials_all = groups[indices]
    feats_by_pat, y_by_pat = defaultdict(list), {}
    ptr = 0
    model.eval()
    for xb, ab, yb in loader:
        xb = xb.to(device); ab = ab.to(device)
        f = extract_window_features(model, xb, ab).cpu()
        bsz = f.shape[0]
        for i in range(bsz):
            s_ = serials_all[ptr + i]
            feats_by_pat[s_].append(f[i]); y_by_pat[s_] = int(yb[i].item())
        ptr += bsz
    pats = list(feats_by_pat.keys())
    w_max = max(len(v) for v in feats_by_pat.values())
    feat_dim = feats_by_pat[pats[0]][0].shape[0]
    F_ = torch.zeros(len(pats), w_max, feat_dim)
    M_ = torch.zeros(len(pats), w_max)
    Y_ = torch.zeros(len(pats), dtype=torch.long)
    for pi, s_ in enumerate(pats):
        ws = feats_by_pat[s_]
        F_[pi, :len(ws)] = torch.stack(ws); M_[pi, :len(ws)] = 1.0; Y_[pi] = y_by_pat[s_]
    return F_, M_, Y_, pats


def train_window_attention_pool(model, tr_idx, val_idx, test_idx, use_band=False, use_seq=False,
                                 epochs=150, patience=25):
    """Entrena WindowAttentionPool SOBRE UN modelo base ya entrenado (sus pesos quedan
    congelados). Demostración autocontenida: no está cableada dentro de run_cv para mantener el
    cambio de bajo riesgo -- una vez validado, se puede integrar al bucle principal."""
    Ftr, Mtr, Ytr, _ = build_patient_feature_bank(model, tr_idx, use_band=use_band, use_seq=use_seq)
    Fva, Mva, Yva, _ = build_patient_feature_bank(model, val_idx, use_band=use_band, use_seq=use_seq)
    Fte, Mte, Yte, pats_te = build_patient_feature_bank(model, test_idx, use_band=use_band, use_seq=use_seq)
    feat_dim = Ftr.shape[-1]
    pool = WindowAttentionPool(feat_dim, num_classes=NUM_CLASSES).to(device)
    cnt = Counter(Ytr.tolist())
    cw = torch.tensor([1.0/cnt.get(c, 1) for c in range(NUM_CLASSES)], dtype=torch.float32)
    cw = (cw/cw.sum()*NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(pool.parameters(), lr=1e-3, weight_decay=1e-2)
    best, bad, best_state = -1.0, 0, None
    for ep in range(1, epochs + 1):
        pool.train()
        out, _ = pool(Ftr.to(device), Mtr.to(device))
        loss = F.cross_entropy(out, Ytr.to(device), weight=cw)
        opt.zero_grad(); loss.backward(); opt.step()
        pool.eval()
        with torch.no_grad():
            out_v, _ = pool(Fva.to(device), Mva.to(device))
            prob_v = torch.softmax(out_v, 1)[:, 1].cpu().numpy()
            vauc = roc_auc_score(Yva.numpy(), prob_v) if len(set(Yva.tolist())) > 1 else float("nan")
        if vauc > best + 1e-4:
            best, bad = vauc, 0; best_state = {k: v.clone() for k, v in pool.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    pool.load_state_dict(best_state); pool.eval()
    with torch.no_grad():
        out_te, w_te = pool(Fte.to(device), Mte.to(device))
        prob_te = torch.softmax(out_te, 1)[:, 1].cpu().numpy()
    pred_te = (prob_te >= 0.5).astype(int); y_te_np = Yte.numpy()
    tp = int(((pred_te == 1) & (y_te_np == 1)).sum()); tn = int(((pred_te == 0) & (y_te_np == 0)).sum())
    fp = int(((pred_te == 1) & (y_te_np == 0)).sum()); fn = int(((pred_te == 0) & (y_te_np == 1)).sum())
    auc = roc_auc_score(y_te_np, prob_te) if len(set(y_te_np.tolist())) > 1 else float("nan")
    print(f"WindowAttentionPool | test AUC: {auc:.4f} | acc: {(tp+tn)/len(y_te_np):.4f} | "
          f"sens: {tp/(tp+fn+1e-8):.4f} | spec: {tn/(tn+fp+1e-8):.4f} | val AUC (selección): {best:.4f} | "
          f"pacientes test: {len(pats_te)}")
    return pool, dict(auc=auc, w=w_te, pats=pats_te)


def _smoke(name, build_fn, loader_fn, idx_pool):
    """Un forward real con UN batch del loader de la variante -> atrapa errores de forma frente a
    los datos ya cacheados. Devuelve True/False y nunca lanza (reporta el traceback resumido)."""
    try:
        idx = np.asarray(idx_pool)[:BATCH]
        model = build_fn(); model.eval()
        xb, ab, yb = next(iter(loader_fn(idx, augment=False, shuffle=False)))
        with torch.no_grad():
            out = model(xb.to(device), ab.to(device))
        logits = out[0] if isinstance(out, (tuple, list)) else out
        ok = (logits.shape[0] == xb.shape[0]) and (logits.shape[1] == NUM_CLASSES)
        msg = "OK  " if ok else "RARO"
        print(f"  [{msg}] {name:16s} batch={xb.shape[0]:3d} -> logits {tuple(logits.shape)}")
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
        return ok
    except Exception as e:
        print(f"  [FALLA] {name:16s} -> {type(e).__name__}: {str(e)[:150]}")
        return False
