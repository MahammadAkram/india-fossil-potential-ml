"""
Shared helpers for the analysis notebooks: study grid, spatial utilities, evaluation metrics,
model helpers and environmental-novelty (MESS) calculation.

Import from any notebook in notebooks/ with:
    import sys; sys.path.append("..")
    from src.utils import *
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import BallTree

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]          # repository root
PBDB_DIR = ROOT / "data" / "raw" / "pbdb"
PBDB_WORLD_CSV = PBDB_DIR / "pbdb_occs.csv"
INDIA_STATES_GEOJSON = ROOT / "data" / "raw" / "boundaries" / "india_states.geojson"

DATA_RAW = ROOT / "data" / "raw"
DATA_GEE = DATA_RAW / "gee"
DATA_GLIM = DATA_RAW / "glim"
DATA_USGS_GEO = DATA_RAW / "usgs_geo8"          # optional: USGS South Asia geologic map (rock age)
DATA_PROCESSED = ROOT / "data" / "processed"

OUT_FIGURES = ROOT / "outputs" / "figures"
OUT_MAPS = ROOT / "outputs" / "maps"
OUT_TABLES = ROOT / "outputs" / "tables"

# ---------------------------------------------------------------------------
# GRID: 30 arc-second (~1 km), EPSG:4326, aligned with WorldClim
# ---------------------------------------------------------------------------
SEED = 42
CRS = "EPSG:4326"
RES = 1 / 120                       # 0.0083333 degrees
LON_MIN, LON_MAX = 68.0, 98.0
LAT_MIN, LAT_MAX = 6.0, 37.5
NCOLS = int(round((LON_MAX - LON_MIN) / RES))    # 3600
NROWS = int(round((LAT_MAX - LAT_MIN) / RES))    # 3780
# GEE crsTransform / rasterio Affine (a, b, c, d, e, f)
CRS_TRANSFORM = [RES, 0, LON_MIN, 0, -RES, LAT_MAX]

EARTH_RADIUS_KM = 6371.0088
# approximate pixel size in km (y, x) at India's mean latitude (22 N), used for distance transforms
PIXEL_KM = (111.32 * RES, 111.32 * RES * np.cos(np.radians(22)))


def lonlat_to_rowcol(lon, lat):
    """Grid row/col for coordinates on the 1 km study grid."""
    col = np.floor((np.asarray(lon) - LON_MIN) / RES).astype(int)
    row = np.floor((LAT_MAX - np.asarray(lat)) / RES).astype(int)
    return row, col


def rowcol_to_lonlat(row, col):
    """Cell-centre coordinates for grid row/col."""
    lon = LON_MIN + (np.asarray(col) + 0.5) * RES
    lat = LAT_MAX - (np.asarray(row) + 0.5) * RES
    return lon, lat


def cell_id(lon, lat):
    """Unique integer id of the 1 km grid cell containing each point."""
    row, col = lonlat_to_rowcol(lon, lat)
    return row * NCOLS + col


def read_on_grid(path, nodata_floor=-9999.0):
    """Read every band of a GeoTIFF onto the full study grid (NROWS x NCOLS) as float32, nodata -> NaN.

    GEE crops exports to the footprint of the clip geometry, so a file can be a *sub-window* of the
    grid (e.g. 3462 x 3520 starting at row 233, col 16). If the file has the grid's resolution and its
    corner lies on a grid line, it is pasted in at that offset (exact, no resampling). Otherwise it is
    re-projected with nearest neighbour and a warning is printed.
    Returns (array [bands, NROWS, NCOLS], how) with how in {"exact", "window", "resampled"}.
    """
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling

    with rasterio.open(path) as src:
        t = src.transform
        out = np.full((src.count, NROWS, NCOLS), np.nan, dtype="float32")
        row0, col0 = (LAT_MAX - t.f) / RES, (t.c - LON_MIN) / RES
        aligned = (np.isclose(t.a, RES) and np.isclose(-t.e, RES) and t.b == 0 and t.d == 0
                   and abs(row0 - round(row0)) < 1e-6 and abs(col0 - round(col0)) < 1e-6)
        r0, c0 = int(round(row0)), int(round(col0))
        if aligned and r0 >= 0 and c0 >= 0 and r0 + src.height <= NROWS and c0 + src.width <= NCOLS:
            out[:, r0:r0 + src.height, c0:c0 + src.width] = src.read().astype("float32")
            how = "exact" if (r0, c0, src.height, src.width) == (0, 0, NROWS, NCOLS) else "window"
        else:
            print(f"WARNING: {Path(path).name} is not aligned with the study grid - resampling (nearest)")
            for b in range(src.count):
                reproject(rasterio.band(src, b + 1), out[b],
                          dst_transform=from_origin(LON_MIN, LAT_MAX, RES, RES), dst_crs=CRS,
                          src_nodata=src.nodata, dst_nodata=np.nan, resampling=Resampling.nearest)
            how = "resampled"
        if src.nodata is not None and not np.isnan(src.nodata):
            out[out == src.nodata] = np.nan
    out[out <= nodata_floor] = np.nan
    return out, how


def block_id(lon, lat, size_deg=1.0):
    """Spatial-CV block id (default 1 x 1 degree, ~110 km)."""
    bx = np.floor(np.asarray(lon) / size_deg).astype(int)
    by = np.floor(np.asarray(lat) / size_deg).astype(int)
    return by * 1000 + bx


# ---------------------------------------------------------------------------
# SPATIAL HELPERS
# ---------------------------------------------------------------------------
def thin_points(df, min_km, lon="lng", lat="lat", priority=None, seed=SEED):
    """Greedy spatial thinning: keep points so that none are closer than min_km.

    priority: optional column; points with higher values are kept first
    (e.g. n_occ). Otherwise the order is random.
    """
    d = df.reset_index(drop=True)
    if priority is not None:
        order = d[priority].rank(method="first", ascending=False).argsort().to_numpy()
    else:
        order = np.random.default_rng(seed).permutation(len(d))

    coords = np.radians(d[[lat, lon]].to_numpy())
    tree = BallTree(coords, metric="haversine")
    radius = min_km / EARTH_RADIUS_KM

    removed = np.zeros(len(d), dtype=bool)
    keep = []
    for i in order:
        if removed[i]:
            continue
        keep.append(i)
        removed[tree.query_radius(coords[i:i + 1], r=radius)[0]] = True
    return d.loc[sorted(keep)].reset_index(drop=True)


def nearest_km(query_df, ref_df, lon="lng", lat="lat"):
    """Distance (km) from each query point to its nearest reference point."""
    tree = BallTree(np.radians(ref_df[[lat, lon]].to_numpy()), metric="haversine")
    dist, _ = tree.query(np.radians(query_df[[lat, lon]].to_numpy()), k=1)
    return dist[:, 0] * EARTH_RADIUS_KM


# ---------------------------------------------------------------------------
# EVALUATION METRICS (presence vs background)
# ---------------------------------------------------------------------------
def continuous_boyce_index(pred_presence, pred_background, n_bins=101, window=0.1):
    """Continuous Boyce Index (Hirzel et al. 2006), moving-window version.

    pred_presence: predicted suitability at (test) presence points.
    pred_background: predicted suitability at background points / all cells.
    Returns Spearman correlation between P/E ratio and suitability (-1..1).
    """
    pp = np.asarray(pred_presence, dtype=float)
    pb = np.asarray(pred_background, dtype=float)
    lo, hi = pb.min(), pb.max()
    width = (hi - lo) * window
    starts = np.linspace(lo, hi - width, n_bins)

    f_ratio, mids = [], []
    for s in starts:
        e = s + width
        p = np.mean((pp >= s) & (pp <= e))
        b = np.mean((pb >= s) & (pb <= e))
        if b > 0:
            f_ratio.append(p / b)
            mids.append(s + width / 2)
    f_ratio = np.array(f_ratio)
    # drop consecutive duplicate ratios (standard practice, ecospat)
    keep = np.r_[True, np.diff(f_ratio) != 0]
    if keep.sum() < 3:
        return np.nan
    return spearmanr(np.array(mids)[keep], f_ratio[keep]).correlation


def tss_max(y_true, y_score):
    """Maximum True Skill Statistic (sensitivity + specificity - 1) and its threshold."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    tss = tpr - fpr
    i = int(np.argmax(tss))
    return tss[i], thr[i]


def omission_rate(train_presence_pred, test_presence_pred, percentile=10):
    """Share of test presences below the 10th-percentile training-presence threshold."""
    thr = np.percentile(train_presence_pred, percentile)
    return float(np.mean(np.asarray(test_presence_pred) < thr))


def top_area_recall(pred_test_presence, pred_all_cells, top_frac=0.2):
    """Share of held-out presences falling in the top `top_frac` of predicted area.
    Random expectation = top_frac."""
    thr = np.quantile(pred_all_cells, 1 - top_frac)
    return float(np.mean(np.asarray(pred_test_presence) >= thr))


def evaluate(y_true, y_score, train_presence_pred=None, area_scores=None):
    """Standard metric bundle (NB07-NB09).

    y_true / y_score: held-out presences (1) and held-out background points (0).
    area_scores: scores of the same model at a *uniform* random sample of study cells
        (`load_area_reference`). Needed for the area-based metrics: the background is drawn in
        proportion to the survey-bias surface, so "top 20 % of background" is NOT "top 20 % of India".

    AUC / pAUC / CBI / TSS: presence vs bias-weighted background ("can the model separate fossil
        cells from surveyed-but-empty cells?").
    AUC_area: presence vs uniform area = mean India-wide percentile of held-out sites (random = 0.5).
    Recall_top20: share of held-out sites inside the top 20 % of India's area (random = 0.20).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pres = y_score[y_true == 1]
    out = {
        "AUC": roc_auc_score(y_true, y_score),
        "pAUC_0.1": roc_auc_score(y_true, y_score, max_fpr=0.1),
        "CBI": continuous_boyce_index(pres, y_score[y_true == 0]),
        "TSS": tss_max(y_true, y_score)[0],
        "AUC_area": np.nan,
        "Recall_top20": np.nan,
        # OR10 needs a threshold from training presences; tree ensembles memorise their training
        # points, so it is only meaningful for MaxEnt (NaN otherwise)
        "OR10": (omission_rate(train_presence_pred, pres)
                 if train_presence_pred is not None else np.nan),
    }
    if area_scores is not None:
        a = np.asarray(area_scores, dtype=float)
        out["AUC_area"] = roc_auc_score(np.r_[np.ones(len(pres)), np.zeros(len(a))], np.r_[pres, a])
        out["Recall_top20"] = top_area_recall(pres, a, 0.2)
    return out


# ---------------------------------------------------------------------------
# MODEL HELPERS (shared by NB07-NB11)
# ---------------------------------------------------------------------------
def predict_score(model, X):
    """Suitability score in [0, 1] for an elapid MaxentModel or any sklearn-style classifier."""
    if type(model).__name__ == "MaxentModel":
        return np.asarray(model.predict(X), dtype=float)
    return model.predict_proba(X)[:, 1]


def spatial_cv(make_model, df, features, fit_kw=None, fold_col="fold", or10=True, area_df=None):
    """Train on all folds but one, test on the held-out fold (spatial blocks).

    make_model: function returning a fresh, unfitted model.
    or10: compute the OR10 omission rate (set False for tree ensembles, see `evaluate`).
    area_df: uniform sample of study cells (`load_area_reference`) for the area-based metrics.
    Returns (per-fold metrics DataFrame, out-of-fold scores array).
    """
    fit_kw = fit_kw or {}
    rows, oof = [], np.full(len(df), np.nan)
    for f in sorted(df[fold_col].unique()):
        tr = (df[fold_col] != f).to_numpy()
        te = ~tr
        m = make_model()
        m.fit(df.loc[tr, features], df.loc[tr, "label"], **fit_kw)
        s_te = predict_score(m, df.loc[te, features])
        s_tr_pres = (predict_score(m, df.loc[tr & (df["label"] == 1).to_numpy(), features])
                     if or10 else None)
        s_area = predict_score(m, area_df[features]) if area_df is not None else None
        res = evaluate(df.loc[te, "label"], s_te, s_tr_pres, s_area)
        res["fold"] = f
        rows.append(res)
        oof[te] = s_te
    return pd.DataFrame(rows), oof


def predict_raster(model, features, stack_path, mask, out_path, chunk_rows=256, nodata=-9999.0):
    """Predict a model over every cell of `mask` using bands of the stack; write a GeoTIFF.

    Returns the prediction array (NaN outside mask).
    """
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(stack_path) as src:
        names = list(src.descriptions)
        idx = [names.index(f) + 1 for f in features]
        profile = src.profile.copy()
        out = np.full((src.height, src.width), np.nan, dtype="float32")
        for r0 in range(0, src.height, chunk_rows):
            h = min(chunk_rows, src.height - r0)
            m = mask[r0:r0 + h]
            if not m.any():
                continue
            block = src.read(idx, window=Window(0, r0, src.width, h))
            X = pd.DataFrame(block[:, m].T, columns=features)
            out[r0:r0 + h][m] = predict_score(model, X)

    profile.update(count=1, dtype="float32", nodata=nodata)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(np.where(np.isnan(out), nodata, out).astype("float32"), 1)
    return out


AREA_REFERENCE = DATA_PROCESSED / "train" / "area_reference.parquet"


def load_area_reference(path=AREA_REFERENCE):
    """Uniform random sample of study cells with all stack values (written by NB06).

    Used for every *area-based* number (Recall_top20, AUC_area, India-wide percentiles), so that
    "top 20 % of India" means the same thing in NB07, NB08 and NB09.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing - run NB06 first")
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# ENVIRONMENTAL NOVELTY (MESS, Elith et al. 2010)
# ---------------------------------------------------------------------------
def mess_values(ref, X):
    """Multivariate Environmental Similarity Surface for the rows of X.

    ref, X: DataFrames with the same continuous columns. ref = the training points (presences +
    background). Returns (mess, most_dissimilar_column_index). mess < 0 means at least one predictor
    lies outside the range seen in training, i.e. the model is extrapolating there.
    """
    sims = []
    for col in X.columns:
        r = np.sort(ref[col].to_numpy(dtype=float))
        p = X[col].to_numpy(dtype=float)
        lo, hi = r[0], r[-1]
        rng_ = (hi - lo) if hi > lo else 1.0
        f = 100.0 * np.searchsorted(r, p, side="left") / len(r)
        s = np.where(f == 0, 100 * (p - lo) / rng_,
            np.where(f <= 50, 2 * f,
            np.where(f < 100, 2 * (100 - f), 100 * (hi - p) / rng_)))
        sims.append(s)
    sims = np.vstack(sims)
    return sims.min(axis=0), sims.argmin(axis=0)


def mess_raster(ref, features, stack_path, mask, chunk_rows=256):
    """MESS over every cell of `mask`. Returns (mess array, most-dissimilar-variable index array)."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(stack_path) as src:
        names = list(src.descriptions)
        idx = [names.index(f) + 1 for f in features]
        out = np.full((src.height, src.width), np.nan, dtype="float32")
        mod = np.full((src.height, src.width), -1, dtype="int16")
        for r0 in range(0, src.height, chunk_rows):
            h = min(chunk_rows, src.height - r0)
            m = mask[r0:r0 + h]
            if not m.any():
                continue
            block = src.read(idx, window=Window(0, r0, src.width, h))
            X = pd.DataFrame(block[:, m].T, columns=features)
            v, k = mess_values(ref[features], X)
            out[r0:r0 + h][m] = v
            mod[r0:r0 + h][m] = k
    return out, mod


# ---------------------------------------------------------------------------
# GEOLOGICAL ERA (from PBDB max_ma)
# ---------------------------------------------------------------------------
ERA_BINS = [0, 2.58, 23.03, 66.0, 145.0, 201.4, 251.9, 298.9, 538.8, 5000]
ERA_LABELS = ["Quaternary", "Neogene", "Paleogene", "Cretaceous", "Jurassic",
              "Triassic", "Permian", "Pre-Permian Paleozoic", "Precambrian"]


def era_from_ma(max_ma):
    return pd.cut(max_ma, bins=ERA_BINS, labels=ERA_LABELS, include_lowest=True)
