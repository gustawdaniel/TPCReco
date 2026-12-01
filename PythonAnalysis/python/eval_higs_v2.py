#!/usr/bin/env python3
"""Comprehensive real-HIγS evaluator for v1/v2/v3 Keras models (single or ensemble) + optional 3D EventFit.

Examples:
  # Single v2 model on 190 mbar O16 peak:
  python /home/jovyan/thesis/tools/eval_higs_v2.py \
      --models /home/jovyan/thesis/runs/v2_hcross_h13fix_aug \
      --run 190mbar --out /home/jovyan/thesis/results/eval_v2_hcross_h13fix_aug.json

  # Ensemble + 3D EventFit on all 594 O16 events:
  python /home/jovyan/thesis/tools/eval_higs_v2.py \
      --models /home/jovyan/thesis/runs/v3_hcross_s1 /home/jovyan/thesis/runs/v3_hcross_s2 \
      --run 190mbar --fit --workers 16 --out /home/jovyan/thesis/results/eval_v3_ens_fit.json
"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import uproot
from scipy import ndimage, optimize

sys.path.insert(0, "/home/jovyan/ELITPC/TPCReco/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/tpcreco_devel_AK/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/thesis/tools")

RUNS = {
    "190mbar": {
        "dir": "/home/jovyan/thesis/data_higs/HIgS_2022_calib/13.1MeV_190mbar_2022-04-12T20-05-29",
        "root": "RecoEvent_2022-04-12T20-05-29_0000.root",
        "gain": 206015.0,
        "e_lo": 5.0,
        "e_hi": 7.0,
        "v_drift": 0.762,   # cm/us
        "f_samp": 25.0,     # MHz
        "t_delay": 10.24,   # us
        "dz_shaping": 2.36, # mm (AGET 232ns shaper delay in classical reco vs true Z)
    },
    "250mbar": {
        "dir": "/home/jovyan/thesis/data_higs/HIgS_2022_calib/13.1MeV_250mbar_2022-04-13T09-50-40",
        "root": "RecoEvent_2022-04-13T09-50-40_0000.root",
        "gain": 60369.0,
        "e_lo": 4.5,
        "e_hi": 7.0,
        "v_drift": 0.405,
        "f_samp": 12.5,
        "t_delay": 20.48,
        "dz_shaping": 1.76, # mm (empirical 12.5 MHz AGET 232ns shaper + discrete sampling Z offset)
    },
}

PHI = np.pi / 6
COS30, SIN30 = np.cos(PHI), np.sin(PHI)
PITCH = 1.5


def to_sz(X):
    """XYZ (..., 3) in mm -> (..., 3, 2) = (s_p, z) in mm matching utility_functions.XYZtoUVWT_single."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    u = -(y - 99.75)
    v = (x + 138.9971) * COS30 - (y - 98.25) * SIN30
    w = (x + 138.9971) * COS30 + (y - 98.25) * SIN30 + 98.75
    return np.stack([np.stack([u, z], -1), np.stack([v, z], -1), np.stack([w, z], -1)], -2)


def seg_dist2(P, A, B):
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(-1), 1e-9)
    t = np.clip(((P[:, None, :] - A[None]) * AB[None]).sum(-1) / L2[None], 0.0, 1.0)
    Q = A[None] + t[..., None] * AB[None]
    return ((P[:, None, :] - Q) ** 2).sum(-1)


def charge_seg_dist(img, pts, n, zbin, t0, dz_shaping=0.0, thr=0.02):
    """Charge-weighted mean distance (mm) from pixels (> thr*max) to reconstructed segments in U/V/W."""
    if n < 1 or not np.all(np.isfinite(pts[: n + 1])):
        return np.nan
    sz = to_sz(pts[: n + 1])  # (n+1, 3, 2)
    num, den = 0.0, 0.0
    for p in range(3):
        q = np.maximum(img[:, :, p], 0.0)
        qm = q.max()
        if qm <= 0:
            continue
        mask = q > thr * qm
        rr, cc = np.nonzero(mask)
        if len(rr) == 0:
            continue
        pix = np.stack([rr * PITCH, (cc - t0) * zbin - dz_shaping], -1)
        w = q[rr, cc]
        A = np.repeat(sz[:1, p], n, 0)
        B = sz[1:, p]
        d = np.sqrt(seg_dist2(pix, A, B).min(1))
        num += float((w * d).sum())
        den += float(w.sum())
    return num / den if den > 0 else np.nan


class RealEventFit:
    """3D straight-segment fit to U/V/W charge maps seeded by CNN predictions."""
    def __init__(self, img, seed, n, zbin, t0, dz_shaping=0.0, thr=0.025, roi_mm=10.0, nsamp=24, lam=1.0, sv=1.5, se=12.0, prior=0.05):
        self.n, self.lam, self.nsamp = n, lam, nsamp
        self.zbin, self.t0, self.dz_shaping = zbin, t0, dz_shaping
        self.seed, self.prior = seed[: n + 1].copy(), prior
        self.isig2 = np.array([1.0 / sv ** 2] + [1.0 / se ** 2] * n)[:, None]
        sz = to_sz(seed[: n + 1])
        self.proj = []
        for p in range(3):
            q = np.maximum(img[:, :, p], 0.0)
            qm = max(float(q.max()), 1e-9)
            mask = q > thr * qm
            rr, cc = np.nonzero(mask)
            pix = np.stack([rr * PITCH, (cc - t0) * zbin - dz_shaping], -1)
            w = q[rr, cc]
            A = np.repeat(sz[:1, p], n, 0)
            B = sz[1:, p]
            near = seg_dist2(pix, A, B).min(1) < roi_mm ** 2 if len(pix) else np.zeros(0, bool)
            D = ndimage.distance_transform_edt(~mask, sampling=(PITCH, zbin)) if mask.any() else np.full(q.shape, 50.0)
            self.proj.append((pix[near], w[near], D))

    def loss(self, theta):
        X = theta.reshape(self.n + 1, 3)
        sz = to_sz(X)
        t = np.linspace(0, 1, self.nsamp)
        tot = 0.0
        for p, (pix, w, D) in enumerate(self.proj):
            A = np.repeat(sz[:1, p], self.n, 0)
            B = sz[1:, p]
            if len(pix):
                d2 = np.minimum(seg_dist2(pix, A, B).min(1), 25.0)
                tot += float((w * d2).sum() / w.sum())
            pts = A[:, None, :] + t[None, :, None] * (B - A)[:, None, :]
            rows = pts[..., 0] / PITCH
            cols = (pts[..., 1] + self.dz_shaping) / self.zbin + self.t0
            dd = ndimage.map_coordinates(D, [rows.ravel(), cols.ravel()], order=1, mode="nearest")
            tot += self.lam * float(np.mean(dd ** 2))
        return tot + self.prior * float(((X - self.seed) ** 2 * self.isig2).sum())

    def fit(self):
        x0 = self.seed.ravel()
        r = optimize.minimize(self.loss, x0, method="Powell", options={"xtol": 0.02, "ftol": 1e-6, "maxfev": 6000})
        out = np.full((4, 3), np.nan)
        out[: self.n + 1] = r.x.reshape(self.n + 1, 3)
        return out, float(r.fun), int(r.nfev)


def _fit_worker(args):
    img, seed, n, zbin, t0, dz_shaping = args
    try:
        out, fun, nfev = RealEventFit(img, seed, n, zbin, t0, dz_shaping=dz_shaping).fit()
        return out, fun, nfev
    except Exception:
        return seed.copy(), np.nan, -1


def load_keras_model(path):
    import tensorflow as tf
    custom = {}
    for modname in ("train_multiprong", "train_multiprong_v2", "train_multiprong_v3"):
        try:
            m = __import__(modname)
            for k in ("CenterImage", "CenterUVWSharedTime", "CenterUVWNoWrap", "PixelToProjection",
                      "SharedTimePixelToProjection", "GeometricCombine", "SoftArgmax2D",
                      "CrossProjTimeFuse", "points_loss", "ends_loss_per_perm", "smooth_scce"):
                if hasattr(m, k):
                    custom[k] = getattr(m, k)
        except Exception:
            pass
    mp = path if path.endswith(".keras") else os.path.join(path, "model.keras")
    if not os.path.exists(mp):
        mp = os.path.join(path, "best_model.keras")
    return tf.keras.models.load_model(mp, custom_objects=custom, compile=False, safe_mode=False)


def print_pix2proj(model, name):
    for lyr in model.layers:
        if hasattr(lyr, "c") and hasattr(lyr, "d"):
            a = np.array(lyr.a.numpy()) * 100.0
            b = np.array(lyr.b.numpy()) * 100.0
            c = np.array(lyr.c.numpy()) * 100.0
            d = np.array(lyr.d.numpy()) * 100.0
            print(f"  [{name}] {lyr.name}: a={np.round(a,4)}, b={np.round(b,2)}, c={np.round(c,5)} mm/cell, d={np.round(d,2)} mm")


def eval_points(name, pred_pts, reco_pts, n_pred, imgs, zbin, t0, dz_shaping, compute_seg_dist=True):
    """Compute full metrics on 2-prong O16 subset (all events have n_reco==2)."""
    n_tot = len(pred_pts)
    agree = (n_pred == 2)
    n_ag = int(agree.sum())

    # Identify alpha (longer) vs carbon (shorter) in classical reco
    L_r0 = np.linalg.norm(reco_pts[:, 1] - reco_pts[:, 0], axis=-1)
    L_r1 = np.linalg.norm(reco_pts[:, 2] - reco_pts[:, 0], axis=-1)
    r_alpha = np.where((L_r0 >= L_r1)[:, None], reco_pts[:, 1], reco_pts[:, 2])
    r_carb  = np.where((L_r0 >= L_r1)[:, None], reco_pts[:, 2], reco_pts[:, 1])

    # Identify alpha (longer) vs carbon (shorter) in pred
    L_p0 = np.linalg.norm(pred_pts[:, 1] - pred_pts[:, 0], axis=-1)
    L_p1 = np.linalg.norm(pred_pts[:, 2] - pred_pts[:, 0], axis=-1)
    p_alpha = np.where((L_p0 >= L_p1)[:, None], pred_pts[:, 1], pred_pts[:, 2])
    p_carb  = np.where((L_p0 >= L_p1)[:, None], pred_pts[:, 2], pred_pts[:, 1])

    # Auto-measure median dz = reco_vz - pred_vz
    dz_auto = float(np.median(reco_pts[agree, 0, 2] - pred_pts[agree, 0, 2])) if n_ag else 0.0

    # Shift pred Z by +dz_shaping to compare on reco Z axis
    shift = np.array([0.0, 0.0, dz_shaping])
    dv = np.linalg.norm((pred_pts[:, 0] + shift) - reco_pts[:, 0], axis=-1)
    da = np.linalg.norm((p_alpha + shift) - r_alpha, axis=-1)
    dc = np.linalg.norm((p_carb + shift) - r_carb, axis=-1)
    de = 0.5 * (da + dc)

    # Best-permutation end error (ignores alpha/carbon label swap)
    da_swap = np.linalg.norm((p_alpha + shift) - r_carb, axis=-1)
    dc_swap = np.linalg.norm((p_carb + shift) - r_alpha, axis=-1)
    de_best = np.minimum(de, 0.5 * (da_swap + dc_swap))
    swapped = (0.5 * (da_swap + dc_swap) + 5.0 < de) & agree
    vtx_near_end = (np.minimum(
        np.linalg.norm((pred_pts[:, 0] + shift) - r_alpha, axis=-1),
        np.linalg.norm((pred_pts[:, 0] + shift) - r_carb, axis=-1),
    ) < 10.0) & (dv > 15.0) & agree

    # Alpha-UP (alpha end has larger Z = longer drift) vs Alpha-DOWN
    alpha_up = (r_alpha[:, 2] > reco_pts[:, 0, 2])
    m_up = agree & alpha_up
    m_dn = agree & (~alpha_up)

    # Opening angle (cos theta between alpha and carbon)
    va = p_alpha - pred_pts[:, 0]
    vc = p_carb - pred_pts[:, 0]
    cos_p = np.sum(va * vc, axis=-1) / (np.linalg.norm(va, axis=-1) * np.linalg.norm(vc, axis=-1) + 1e-9)
    ang_p = np.degrees(np.arccos(np.clip(cos_p, -1, 1)))
    vra = r_alpha - reco_pts[:, 0]
    vrc = r_carb - reco_pts[:, 0]
    cos_r = np.sum(vra * vrc, axis=-1) / (np.linalg.norm(vra, axis=-1) * np.linalg.norm(vrc, axis=-1) + 1e-9)
    ang_r = np.degrees(np.arccos(np.clip(cos_r, -1, 1)))

    seg_d = []
    if compute_seg_dist:
        for i in np.where(agree)[0]:
            seg_d.append(charge_seg_dist(imgs[i], pred_pts[i], 2, zbin, t0, dz_shaping=dz_shaping))
    seg_d = np.array(seg_d) if len(seg_d) else np.array([np.nan])

    res = {
        "name": name,
        "n_tot": n_tot,
        "agree_n": n_ag,
        "agree_pct": 100.0 * n_ag / max(n_tot, 1),
        "dz_auto_mm": dz_auto,
        "dz_used_mm": dz_shaping,
        "v_med": float(np.median(dv[agree])),
        "v_lt5": float(100.0 * np.mean(dv[agree] < 5.0)),
        "v_lt10": float(100.0 * np.mean(dv[agree] < 10.0)),
        "alpha_med": float(np.median(da[agree])),
        "alpha_lt10": float(100.0 * np.mean(da[agree] < 10.0)),
        "carb_med": float(np.median(dc[agree])),
        "carb_lt10": float(100.0 * np.mean(dc[agree] < 10.0)),
        "ends_med": float(np.median(de_best[agree])),
        "ends_lt10": float(100.0 * np.mean(de_best[agree] < 10.0)),
        "alpha_up_n": int(m_up.sum()),
        "alpha_up_med": float(np.median(da[m_up])) if m_up.sum() else np.nan,
        "alpha_up_lt10": float(100.0 * np.mean(da[m_up] < 10.0)) if m_up.sum() else np.nan,
        "alpha_dn_n": int(m_dn.sum()),
        "alpha_dn_med": float(np.median(da[m_dn])) if m_dn.sum() else np.nan,
        "alpha_dn_lt10": float(100.0 * np.mean(da[m_dn] < 10.0)) if m_dn.sum() else np.nan,
        "swap_pct": float(100.0 * swapped.sum() / max(n_ag, 1)),
        "vtx_at_end_pct": float(100.0 * vtx_near_end.sum() / max(n_ag, 1)),
        "L_alpha_med": float(np.median(np.maximum(L_p0, L_p1)[agree])),
        "L_carb_med": float(np.median(np.minimum(L_p0, L_p1)[agree])),
        "ang_med_deg": float(np.median(ang_p[agree])),
        "reco_L_alpha_med": float(np.median(np.maximum(L_r0, L_r1)[agree])),
        "reco_L_carb_med": float(np.median(np.minimum(L_r0, L_r1)[agree])),
        "reco_ang_med_deg": float(np.median(ang_r[agree])),
        "seg_dist_med_mm": float(np.nanmedian(seg_d)),
    }
    print(f"\n=== {name} (n={n_tot}, agree={n_ag}/{n_tot} = {res['agree_pct']:.1f}%, dz_auto={dz_auto:+.2f} mm, used={dz_shaping:+.2f} mm) ===")
    print(f"  Vertex   : med={res['v_med']:.2f} mm | <5mm: {res['v_lt5']:.1f}% | <10mm: {res['v_lt10']:.1f}%")
    print(f"  Alpha end: med={res['alpha_med']:.2f} mm | <10mm: {res['alpha_lt10']:.1f}%  [UP (n={res['alpha_up_n']}): med={res['alpha_up_med']:.2f} mm (<10mm {res['alpha_up_lt10']:.1f}%) | DOWN (n={res['alpha_dn_n']}): med={res['alpha_dn_med']:.2f} mm (<10mm {res['alpha_dn_lt10']:.1f}%)]")
    print(f"  Carb end : med={res['carb_med']:.2f} mm | <10mm: {res['carb_lt10']:.1f}%")
    print(f"  Ends mean: med={res['ends_med']:.2f} mm | <10mm: {res['ends_lt10']:.1f}% | swap={res['swap_pct']:.1f}% | vtx@end={res['vtx_at_end_pct']:.1f}%")
    print(f"  Physics  : L_a={res['L_alpha_med']:.1f} (reco {res['reco_L_alpha_med']:.1f}) mm | L_C={res['L_carb_med']:.1f} (reco {res['reco_L_carb_med']:.1f}) mm | ang={res['ang_med_deg']:.1f} (reco {res['reco_ang_med_deg']:.1f}) deg")
    print(f"  Seg-dist (charge->track): med={res['seg_dist_med_mm']:.3f} mm")
    return res, dv, da, dc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="One or more model dirs or .keras paths")
    p.add_argument("--run", choices=["190mbar", "250mbar"], default="190mbar")
    p.add_argument("--thr", type=float, default=0.0, help="Optional relative threshold (e.g. 0.015 or 0.02)")
    p.add_argument("--mc-vdrift", type=float, default=0.762)
    p.add_argument("--mc-fsamp", type=float, default=25.0)
    p.add_argument("--mc-tdelay", type=float, default=10.24)
    p.add_argument("--fit", action="store_true", help="Also run 3D EventFit on all O16 events")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--agg", choices=["median", "mean"], default="median", help="Ensemble point aggregation (median rejects single-model outliers)")
    p.add_argument("--out", default=None, help="Output JSON summary path")
    a = p.parse_args()

    cfg = RUNS[a.run]
    zbin = cfg["v_drift"] * 10.0 / cfg["f_samp"]
    t0 = cfg["t_delay"] * cfg["f_samp"]

    # Load E_pos from ROOT MLData
    root_p = os.path.join(cfg["dir"], cfg["root"])
    f = uproot.open(root_p)
    q_arr = f["MLData"]["hitCharge"].array(library="np")
    e_pos = np.array([np.sum(x[x > 0]) / cfg["gain"] for x in q_arr])

    # Load TFRecords
    import tensorflow as tf
    import mltree_tfrecord as mt
    shards = sorted(glob.glob(os.path.join(cfg["dir"], "TFRecord", "*.tfrecord.gz")))
    ds = mt.load_dataset(shards, normalise=None, target="reco", keep_info=True)

    imgs, recos, n_recos, ev_ids = [], [], [], []
    for item in ds:
        imgs.append(item["image"].numpy())
        recos.append(item["target"].numpy().T)  # (4, 3)
        n_recos.append(int(item["n_reco_segments"].numpy()))
        ev_ids.append(int(item["event_id"].numpy()))
    imgs = np.array(imgs, dtype=np.float32)
    recos = np.array(recos, dtype=np.float32)
    n_recos = np.array(n_recos, dtype=np.int32)
    ev_ids = np.array(ev_ids, dtype=np.int32)

    o16_mask = (e_pos >= cfg["e_lo"]) & (e_pos < cfg["e_hi"]) & (n_recos == 2)
    o16_idx = np.where(o16_mask)[0]
    print(f"Loaded {len(imgs)} events from {a.run}; O16 peak [{cfg['e_lo']}, {cfg['e_hi']}) MeV with n_reco==2: {len(o16_idx)}")

    # Preprocess images for CNN
    x_in = np.maximum(imgs[o16_idx], 0.0)
    mx = np.maximum(x_in.max(axis=(1, 2, 3), keepdims=True), 1e-6)
    x_in = x_in / mx
    if a.thr > 0:
        x_in = np.where(x_in >= a.thr, x_in, 0.0)

    # Run all models
    all_p3, all_pts = [], []
    for mp in a.models:
        m = load_keras_model(mp)
        print_pix2proj(m, os.path.basename(mp.rstrip("/")))
        out = m.predict(x_in, batch_size=16, verbose=0)
        nt = np.asarray(out["n_tracks"])
        if nt.ndim == 2 and nt.shape[1] >= 2:
            ex = np.exp(nt - nt.max(axis=1, keepdims=True))
            probs = ex / ex.sum(axis=1, keepdims=True)
            p3 = probs[:, -1]  # class 1 for 2-class (2p vs 3a), class 2 for 3-class (p vs 2p vs 3a)
        else:
            p3 = nt.reshape(-1)
        pts = out["points"] * 100.0  # (N, 4, 3) in MC geometry mm
        # Map Z from each model's MC z_mm_per_cell (from args.json if present) to run geometry
        mp_dir = mp if os.path.isdir(mp) else os.path.dirname(mp)
        args_p = os.path.join(mp_dir, "args.json")
        mc_zbin = float(json.load(open(args_p)).get("z_mm_per_cell", a.mc_vdrift * 10.0 / a.mc_fsamp)) if os.path.exists(args_p) else (a.mc_vdrift * 10.0 / a.mc_fsamp)
        if abs(zbin - mc_zbin) > 1e-4:
            pts[..., 2] = pts[..., 2] * (zbin / mc_zbin)
        all_p3.append(p3)
        all_pts.append(pts)

    p3_mean = np.mean(all_p3, axis=0)
    n_pred = np.where(p3_mean > 0.5, 3, 2)
    # For 2-prong ensemble averaging, align ends (long=1, short=2) before averaging
    aligned = []
    for pts in all_pts:
        L0 = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=-1)
        L1 = np.linalg.norm(pts[:, 2] - pts[:, 0], axis=-1)
        ap = np.where((L0 >= L1)[:, None], pts[:, 1], pts[:, 2])
        cp = np.where((L0 >= L1)[:, None], pts[:, 2], pts[:, 1])
        arr = pts.copy()
        arr[:, 1] = ap
        arr[:, 2] = cp
        aligned.append(arr)
    pts_ens = np.median(aligned, axis=0) if a.agg == "median" else np.mean(aligned, axis=0)

    # Also compute classical reco seg_dist on O16!
    reco_seg_d = [charge_seg_dist(imgs[i], recos[i], 2, zbin, t0, dz_shaping=0.0) for i in o16_idx]
    print(f"\n[Reference] Classical TPCReco seg_dist median: {np.nanmedian(reco_seg_d):.3f} mm")

    summary = {"run": a.run, "models": a.models, "thr": a.thr, "reco_seg_dist_med_mm": float(np.nanmedian(reco_seg_d))}
    res_cnn, dv, da, dc = eval_points("CNN" + (" (ens)" if len(a.models) > 1 else ""), pts_ens, recos[o16_idx], n_pred, imgs[o16_idx], zbin, t0, cfg["dz_shaping"])
    summary["cnn"] = res_cnn

    # Check ev 4 and ev 60 specifically if 190mbar!
    if a.run == "190mbar":
        for target_ev in (4, 60, 61, 143, 159, 2918, 2933):
            pos = np.where(o16_idx == target_ev)[0]
            if len(pos):
                j = pos[0]
                print(f"  Diagnostic ev {target_ev:4d}: n_pred={n_pred[j]} (p3={p3_mean[j]:.3f}) | dv={dv[j]:.1f} mm | da={da[j]:.1f} mm | dc={dc[j]:.1f} mm")

    if a.fit:
        print(f"\nRunning 3D EventFit on {len(o16_idx)} O16 events with {a.workers} workers...")
        t_start = time.time()
        # Note: pass CNN seed in true Z, EventFit converts pixel Z via -dz_shaping!
        tasks = [(imgs[o16_idx[i]], pts_ens[i], int(n_pred[i]), zbin, t0, cfg["dz_shaping"]) for i in range(len(o16_idx))]
        with Pool(a.workers) as pool:
            fit_res = pool.map(_fit_worker, tasks)
        pts_fit = np.array([r[0] for r in fit_res], dtype=np.float32)
        print(f"EventFit finished in {time.time() - t_start:.1f} s")
        res_fit, dvf, daf, dcf = eval_points("CNN + EventFit", pts_fit, recos[o16_idx], n_pred, imgs[o16_idx], zbin, t0, cfg["dz_shaping"])
        summary["cnn_fit"] = res_fit
    else:
        pts_fit = None

    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as fp:
            json.dump(summary, fp, indent=2)
        npz_p = a.out.replace(".json", ".npz")
        np.savez(npz_p, o16_idx=o16_idx, n_pred=n_pred, p3=p3_mean, pts_cnn=pts_ens, reco=recos[o16_idx],
                 pts_fit=pts_fit if pts_fit is not None else np.zeros((0, 4, 3)))
        print(f"\nSaved summary -> {a.out} and arrays -> {npz_p}")


if __name__ == "__main__":
    main()
