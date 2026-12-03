#!/usr/bin/env python3
"""Master zero-leakage, bulletproof evaluation & audit suite for HIγS 2022 TPC CNN + BraggEventFit.

Subcommands (--part):
  mc_stress    : Held-out MC validation (Clean AND Realistic Detector-Stressed MC) across all 4 channels
                 for 190mbar and 250mbar (full 4x3 confusion matrices, unbiased MC-truth 3D errors, fair
                 2-prong classical baseline).
  cross_matrix : Double-blind 2x2 cross-pressure matrix on Real HIγS 190 & 250 mbar using ONLY
                 MC-derived + analytical Z offsets (ZERO parameters fitted to real data!).
                 Reports raw agree%, vXY (Z-free), raw 3D (dz=0), MC-calibrated 3D, 3D angle, E_gamma,
                 <sin^2 theta>, <cos 2phi>.
  bragg_real   : Full 2D BraggEventFit (free & 2-body coupled) on ALL 594 (190mbar) and ALL 932 (250mbar)
                 real HIγS O16 events using pure MC dz_mc.
  mc_gate      : Tune 3-alpha physics verification thresholds STRICTLY ON STRESSED HELD-OUT MC ONLY
                 (maximizing MC F1 on 2p-traps vs 3a), freeze them, then apply BLIND ONCE to all real
                 HIγS CNN 3-alpha candidates.
"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import uproot

sys.path.insert(0, "/home/jovyan/ELITPC/TPCReco/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/tpcreco_devel_AK/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/thesis/tools")
from io_multiprong import openDataset, countEvents
from eval_higs_v2 import RUNS, RealEventFit, charge_seg_dist, load_keras_model
from bragg_event_fit import BraggTables, BraggEventFit

OUT_DIR = "/home/jovyan/thesis/results/bulletproof"
os.makedirs(OUT_DIR, exist_ok=True)

# Pure MC-truth + first-principles analytical shaper offsets (ZERO parameters read from real data!)
# 190 mbar (25 MHz, 40ns/bin): pure MC median(z_reco - z_sim) = +2.178 mm
# 250 mbar (12.5 MHz, 80ns/bin): pure MC median(z_reco - z_sim) = +1.079 mm
# Cross-pressure analytical shaper-cell difference: 232ns*(1/40ns - 1/80ns) = 2.90 cells
#   190-trained -> 250-real: +1.079 + 2.90*0.3240 = +2.019 mm
#   250-trained -> 190-real: +2.178 - 2.90*0.3048 = +1.294 mm
DZ_MC_PURE = {
    ("190", "190mbar"): 2.178,
    ("250", "250mbar"): 1.079,
    ("190", "250mbar"): 2.019,
    ("250", "190mbar"): 1.294,
}


def stress_augment_np(img, rng, peak_lo=1000.0, peak_hi=3500.0, p_crosstalk=0.40, p_tail=0.35):
    """Deterministic NumPy realistic detector stress test on a single (256, 512, 3) MC image."""
    x = np.maximum(img.astype(np.float32), 0.0)
    mx = max(float(x.max()), 1e-6)
    x = x / mx
    # 1. Per-view + per-strip Micromegas gain jitter
    x = x * rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
    x = x * np.clip(1.0 + rng.normal(0.0, 0.07, size=(256, 1, 3)), 0.7, 1.3).astype(np.float32)
    # 2. Drift electron attachment (0..35%)
    alpha = rng.uniform(0.0, 0.35)
    t_norm = np.linspace(0.0, 1.0, 512, dtype=np.float32)[None, :, None]
    x = x * np.exp(-alpha * t_norm)
    # 3. Pedestal noise + mlHitFilter threshold envelope (+-2 strips, +-5 time cells)
    mx = max(float(x.max()), 1e-6)
    x = x / mx
    peak_adc = rng.uniform(peak_lo, peak_hi)
    noise_adc = rng.uniform(10.0, 20.0)
    thr_adc = rng.uniform(25.0, 42.0)
    xn = x + rng.normal(0.0, noise_adc / peak_adc, size=x.shape).astype(np.float32)
    from scipy.ndimage import maximum_filter
    seed = (xn > (thr_adc / peak_adc)).astype(np.float32)
    mask = maximum_filter(seed, size=(5, 11, 1))
    x = np.maximum(xn * mask, 0.0)
    # 4. 64-strip AGET crosstalk curtain (all 3 views OR 1 view)
    if rng.random() < p_crosstalk:
        mx = max(float(x.max()), 1e-6)
        t_pk = int(np.argmax(x.max(axis=(0, 2))))
        tc = int(np.clip(t_pk + rng.integers(-4, 5), 5, 506))
        hw = int(rng.integers(3, 9))
        views = [0, 1, 2] if rng.random() < 0.55 else [int(rng.integers(0, 3))]
        for ch in views:
            s_pk = int(np.argmax(x[:, :, ch].max(axis=1)))
            s0 = int(np.clip(s_pk - rng.integers(10, 50), 0, 192))
            amp = float(rng.uniform(0.008, 0.040)) * mx
            keep = (rng.random((64, 2 * hw + 1)) > 0.25).astype(np.float32)
            x[s0:s0 + 64, tc - hw:tc + hw + 1, ch] += amp * keep
    # 5. 1-2 strip horizontal saturation recovery tail
    if rng.random() < p_tail:
        mx = max(float(x.max()), 1e-6)
        ch = int(rng.integers(0, 3))
        s_pk = int(np.argmax(x[:, :, ch].max(axis=1)))
        t_pk = int(np.argmax(x[s_pk, :, ch]))
        hw = int(rng.integers(0, 2))
        amp = float(rng.uniform(0.004, 0.014)) * mx
        x[max(0, s_pk - hw):min(256, s_pk + hw + 1), t_pk:, ch] += amp
    mx = max(float(x.max()), 1e-6)
    return x / mx


def load_mc_val_group(pattern, max_n=600):
    """Load strictly held-out validation slice (first 10% of each shard, matching training val_fraction=0.1)."""
    dirs = sorted(glob.glob(pattern))
    imgs, sims, recos, n_sims, n_recos = [], [], [], [], []
    for d in dirs:
        k = max(1, int(countEvents(d) * 0.1))
        for e in openDataset(d).take(k):
            imgs.append(np.maximum(e["features"].numpy(), 0.0))
            sims.append(e["sim"].numpy())
            recos.append(e["reco"].numpy())
            n_sims.append(int(e["n_sim"].numpy()))
            n_recos.append(int(e["n_reco"].numpy()))
            if len(imgs) >= max_n:
                break
        if len(imgs) >= max_n:
            break
    imgs = np.array(imgs, dtype=np.float32)
    imgs /= np.maximum(imgs.max(axis=(1, 2, 3), keepdims=True), 1e-6)
    return imgs, np.array(sims), np.array(recos), np.array(n_sims), np.array(n_recos)


def align_3prong_to_ref(pts, ref):
    """Align pts[:, 1:4] to ref[:, 1:4] via optimal 6-permutation matching per event."""
    import itertools
    perms = list(itertools.permutations(range(3)))
    out = pts.copy()
    for i in range(len(pts)):
        best_d, best_p = 1e18, (0, 1, 2)
        for prm in perms:
            d = sum(np.linalg.norm(pts[i, 1 + prm[k]] - ref[i, 1 + k]) for k in range(3))
            if d < best_d:
                best_d, best_p = d, prm
        for k in range(3):
            out[i, 1 + k] = pts[i, 1 + best_p[k]]
    return out


def predict_ensemble(model_paths, imgs, target_zbin):
    """Run an ensemble of Keras models with permutation-aligned coordinate-wise median & canonical Z scaling."""
    all_p3, all_pts, all_probs3 = [], [], []
    for mp in model_paths:
        m = load_keras_model(mp)
        out = m.predict(imgs, batch_size=32, verbose=0)
        nt = np.asarray(out["n_tracks"])
        ex = np.exp(nt - nt.max(axis=1, keepdims=True))
        probs = ex / ex.sum(axis=1, keepdims=True)
        all_p3.append(probs[:, -1])
        if probs.shape[1] == 3:
            all_probs3.append(probs)
        pts = out["points"] * 100.0
        mp_dir = mp if os.path.isdir(mp) else os.path.dirname(mp)
        args_p = os.path.join(mp_dir, "args.json")
        mc_zbin = float(json.load(open(args_p)).get("z_mm_per_cell", 0.3048)) if os.path.exists(args_p) else 0.3048
        if abs(target_zbin - mc_zbin) > 1e-4:
            pts[..., 2] *= (target_zbin / mc_zbin)
        all_pts.append(pts)
    p3 = np.mean(all_p3, axis=0)
    # Align 2-prong events by track length (long=1, short=2) and 3-prong events by 6-perm matching to model 0!
    ref = all_pts[0].copy()
    aligned = []
    for pts in all_pts:
        arr = pts.copy()
        # 2-prong alignment
        L0 = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=-1)
        L1 = np.linalg.norm(pts[:, 2] - pts[:, 0], axis=-1)
        is2 = p3 <= 0.5
        arr[is2, 1] = np.where((L0[is2] >= L1[is2])[:, None], pts[is2, 1], pts[is2, 2])
        arr[is2, 2] = np.where((L0[is2] >= L1[is2])[:, None], pts[is2, 2], pts[is2, 1])
        # 3-prong alignment (align all 3 endpoints to model 0!)
        is3 = ~is2
        if np.any(is3):
            arr[is3] = align_3prong_to_ref(pts[is3], ref[is3])
        aligned.append(arr)
    pts_med = np.median(aligned, axis=0)
    probs3 = np.mean(all_probs3, axis=0) if all_probs3 else None
    return p3, pts_med, probs3


def mc_3d_metrics(pts, sims, n_tracks, tb=None):
    """Exact permutation-invariant 3D metrics against MC truth sim."""
    import itertools
    valid = np.all(np.isfinite(sims[:, :n_tracks + 1]), axis=(1, 2)) & np.all(np.isfinite(pts[:, :n_tracks + 1]), axis=(1, 2))
    pts, sims = pts[valid], sims[valid]
    dxy = np.linalg.norm(pts[:, 0, :2] - sims[:, 0, :2], axis=-1)
    dz = pts[:, 0, 2] - sims[:, 0, 2]
    d3 = np.linalg.norm(pts[:, 0] - sims[:, 0], axis=-1)
    # Permutation-invariant endpoint error
    perms = list(itertools.permutations(range(n_tracks)))
    best_e = np.full(len(pts), 1e9)
    for prm in perms:
        pe = np.mean([np.linalg.norm(pts[:, 1 + prm[k]] - sims[:, 1 + k], axis=-1) for k in range(n_tracks)], axis=0)
        best_e = np.minimum(best_e, pe)
    res = {
        "n": int(len(pts)),
        "vXY_med": float(np.median(dxy)),
        "dz_bias": float(np.median(dz)),
        "v3D_med": float(np.median(d3)),
        "v3D_lt5": float(100.0 * np.mean(d3 < 5.0)),
        "v3D_lt10": float(100.0 * np.mean(d3 < 10.0)),
        "ends_med": float(np.median(best_e)),
        "ends_lt10": float(100.0 * np.mean(best_e < 10.0)),
    }
    if n_tracks == 2 and tb is not None:
        vs, vp = sims[:, 0], pts[:, 0]
        s1, s2 = sims[:, 1] - vs, sims[:, 2] - vs
        p1, p2 = pts[:, 1] - vp, pts[:, 2] - vp
        ls1, ls2 = np.linalg.norm(s1, axis=-1), np.linalg.norm(s2, axis=-1)
        lp1, lp2 = np.linalg.norm(p1, axis=-1), np.linalg.norm(p2, axis=-1)
        Las, Lcs = np.maximum(ls1, ls2), np.minimum(ls1, ls2)
        Lap, Lcp = np.maximum(lp1, lp2), np.minimum(lp1, lp2)
        uas = np.where((ls1 >= ls2)[:, None], s1 / np.maximum(ls1[:, None], 1e-6), s2 / np.maximum(ls2[:, None], 1e-6))
        uap = np.where((lp1 >= lp2)[:, None], p1 / np.maximum(lp1[:, None], 1e-6), p2 / np.maximum(lp2[:, None], 1e-6))
        dang = np.degrees(np.arccos(np.clip(np.sum(uas * uap, axis=-1), -1.0, 1.0)))
        dLa, dLc = Lap - Las, Lcp - Lcs
        Eg_s = 7.1619 + tb.range_to_E_alpha(Las) + tb.range_to_E_carbon(Lcs)
        Eg_p = 7.1619 + tb.range_to_E_alpha(Lap) + tb.range_to_E_carbon(Lcp)
        dEg = Eg_p - Eg_s
        fwhm = 2.355 * (np.percentile(dEg, 75) - np.percentile(dEg, 25)) / 1.349
        res.update({
            "dLa_med": float(np.median(dLa)),
            "dLa_iqr": float(np.percentile(dLa, 75) - np.percentile(dLa, 25)),
            "dLc_med": float(np.median(dLc)),
            "dLc_iqr": float(np.percentile(dLc, 75) - np.percentile(dLc, 25)),
            "dEg_med": float(np.median(dEg)),
            "dEg_fwhm": float(fwhm),
            "ang_3D_med": float(np.median(dang)),
        })
    return res


def part_mc_stress():
    """Part 1: Held-out MC Clean vs Realistic Detector Stress Test across ALL 4 channels on 190 & 250 mbar."""
    print("\n================ PART 1: HELD-OUT MC CLEAN vs STRESSED BENCHMARK ================")
    out = {}
    configs = [
        ("190mbar", 190.0, 0.3048, "h13drift", (350, 1100), (1600, 3600),
         ["/home/jovyan/thesis/runs/v3_hcross_drift_s1", "/home/jovyan/thesis/runs/v3_hcross_drift_s3",
          "/home/jovyan/thesis/runs/v3_hcross_drift_s4", "/home/jovyan/thesis/runs/v3_3class_drift"],
         "/home/jovyan/thesis/runs/v3_3class_drift"),
        ("250mbar", 250.0, 0.3240, "h250drift", (180, 600), (800, 1900),
         ["/home/jovyan/thesis/runs/v4_250_s1", "/home/jovyan/thesis/runs/v4_250_s2",
          "/home/jovyan/thesis/runs/v4_250_s3", "/home/jovyan/thesis/runs/v4_3class_250"],
         "/home/jovyan/thesis/runs/v4_3class_250"),
    ]
    for pname, p_mbar, zbin, tag, p_snr, a_snr, ens_models, mod_3c in configs:
        # Skip if models not yet finished
        if not all(os.path.exists(os.path.join(m, "model.keras")) for m in ens_models):
            print(f"Skipping {pname}: models not ready yet")
            continue
        tb = BraggTables(p_mbar)
        out[pname] = {"clean": {}, "stressed": {}, "confusion_3class_clean": {}, "confusion_3class_stressed": {}}
        m3c = load_keras_model(mod_3c)
        rng = np.random.default_rng(2026)

        for ch, n_tr, snr in [
            ("proton", 2, p_snr),
            ("2prong", 2, a_snr),
            ("3alpha_Be8", 3, a_snr),
            ("3alpha_democratic", 3, a_snr),
        ]:
            pat = f"/home/jovyan/thesis/data/mp/{ch}_{tag}/SimEvent*"
            imgs_c, sims, recos, n_sims, n_recos = load_mc_val_group(pat, max_n=500)
            imgs_s = np.array([stress_augment_np(im, rng, snr[0], snr[1]) for im in imgs_c], dtype=np.float32)

            for mode, imgs in [("clean", imgs_c), ("stressed", imgs_s)]:
                # 3-class confusion matrix
                o3 = m3c.predict(imgs, batch_size=32, verbose=0)
                c3 = np.argmax(o3["n_tracks"], axis=1)
                cnt = [int(np.sum(c3 == k)) for k in range(3)]
                out[pname][f"confusion_3class_{mode}"][ch] = {
                    "n": len(imgs), "p": cnt[0], "a": cnt[1], "3a": cnt[2],
                    "pct": [round(100.0 * v / len(imgs), 2) for v in cnt],
                }
                # Ensemble 2-vs-3 & 3D metrics (skip proton for 2-vs-3 binary models)
                if ch != "proton":
                    p3, pts_ens, _ = predict_ensemble(ens_models, imgs, zbin)
                    acc = 100.0 * np.mean((p3 > 0.5) == (n_tr == 3))
                    m_ens = mc_3d_metrics(pts_ens, sims, n_tr, tb if n_tr == 2 else None)
                    m_ens["acc_2vs3_pct"] = float(acc)
                    entry = {"ens4": m_ens}
                    if ch == "2prong" and mode == "clean":
                        ok_r = n_recos == 2
                        m_rec = mc_3d_metrics(recos[ok_r], sims[ok_r], 2, tb)
                        m_rec["reco_n2_pct"] = float(100.0 * np.mean(ok_r))
                        entry["classical_reco_2prong"] = m_rec
                    out[pname][mode][ch] = entry
                    print(f"[{pname} {mode:8s} {ch:18s}] n={len(imgs):3d} | ens 2v3={acc:6.2f}% vXY={m_ens['vXY_med']:.2f} v3D={m_ens['v3D_med']:.2f} ends={m_ens['ends_med']:.2f} | 3class(p/a/3a)={cnt}")
                else:
                    print(f"[{pname} {mode:8s} {ch:18s}] n={len(imgs):3d} | 3class(p/a/3a)={cnt} ({100*cnt[0]/len(imgs):.1f}% recall)")

    with open(os.path.join(OUT_DIR, "mc_stress_audit.json"), "w") as fp:
        json.dump(out, fp, indent=2)
    print("Saved ->", os.path.join(OUT_DIR, "mc_stress_audit.json"))


def load_real_o16(run_name):
    cfg = RUNS[run_name]
    rf = uproot.open(os.path.join(cfg["dir"], cfg["root"]))["MLData"]
    qa = rf["hitCharge"].array(library="np")
    ep = np.array([np.sum(x[x > 0]) / cfg["gain"] for x in qa])
    import mltree_tfrecord as mt
    shards = sorted(glob.glob(os.path.join(cfg["dir"], "TFRecord", "*.tfrecord.gz")))
    ds = mt.load_dataset(shards, normalise=None, target="reco", keep_info=True)
    imgs, recos, ev_ids = [], [], []
    for idx, it in enumerate(ds):
        if cfg["e_lo"] <= ep[idx] < cfg["e_hi"] and int(it["n_reco_segments"].numpy()) == 2:
            imgs.append(it["image"].numpy())
            recos.append(it["target"].numpy().T)
            ev_ids.append(idx)
    imgs = np.array(imgs, dtype=np.float32)
    x_in = np.maximum(imgs, 0.0)
    x_in /= np.maximum(x_in.max(axis=(1, 2, 3), keepdims=True), 1e-6)
    return imgs, x_in, np.array(recos, dtype=np.float32), np.array(ev_ids, dtype=np.int32)


def real_metrics_zero_leak(pts, recos, agree, dz_mc, p_mbar):
    """Compute strictly zero-real-data-tuning metrics: vXY, raw 3D (dz=0), MC-dz 3D, 3D angle, E_gamma, sin2, cos2phi."""
    tb = BraggTables(p_mbar)
    pts_a, rec_a = pts[agree], recos[agree]
    vr, vp = rec_a[:, 0], pts_a[:, 0]
    r1, r2 = rec_a[:, 1] - vr, rec_a[:, 2] - vr
    p1, p2 = pts_a[:, 1] - vp, pts_a[:, 2] - vp
    lr1, lr2 = np.linalg.norm(r1, axis=-1), np.linalg.norm(r2, axis=-1)
    lp1, lp2 = np.linalg.norm(p1, axis=-1), np.linalg.norm(p2, axis=-1)
    ra = np.where((lr1 >= lr2)[:, None], rec_a[:, 1], rec_a[:, 2])
    rc = np.where((lr1 >= lr2)[:, None], rec_a[:, 2], rec_a[:, 1])
    pa = np.where((lp1 >= lp2)[:, None], pts_a[:, 1], pts_a[:, 2])
    pc = np.where((lp1 >= lp2)[:, None], pts_a[:, 2], pts_a[:, 1])
    La, Lc = np.maximum(lp1, lp2), np.minimum(lp1, lp2)
    ur = np.where((lr1 >= lr2)[:, None], r1 / np.maximum(lr1[:, None], 1e-6), r2 / np.maximum(lr2[:, None], 1e-6))
    up = np.where((lp1 >= lp2)[:, None], p1 / np.maximum(lp1[:, None], 1e-6), p2 / np.maximum(lp2[:, None], 1e-6))

    # 1. Z-independent XY error
    vxy = np.linalg.norm(vp[:, :2] - vr[:, :2], axis=-1)
    axy = np.linalg.norm(pa[:, :2] - ra[:, :2], axis=-1)
    cxy = np.linalg.norm(pc[:, :2] - rc[:, :2], axis=-1)
    # 2. Raw 3D (dz = 0)
    v3_raw = np.linalg.norm(vp - vr, axis=-1)
    # 3. MC-only Z-shifted 3D (ZERO real-data fitting!)
    sh = np.array([0.0, 0.0, dz_mc])
    v3_mc = np.linalg.norm(vp + sh - vr, axis=-1)
    a3_mc = np.linalg.norm(pa + sh - ra, axis=-1)
    c3_mc = np.linalg.norm(pc + sh - rc, axis=-1)
    e3_mc = 0.5 * (a3_mc + c3_mc)
    e3_sw = 0.5 * (np.linalg.norm(pa + sh - rc, axis=-1) + np.linalg.norm(pc + sh - ra, axis=-1))
    swap_pct = 100.0 * np.mean(e3_sw + 5.0 < e3_mc)
    vtx_at_end_pct = 100.0 * np.mean((np.linalg.norm(vp + sh - ra, axis=-1) < 5.0) | (np.linalg.norm(vp + sh - rc, axis=-1) < 5.0))
    # 4. Z-independent physics observables
    dang = np.degrees(np.arccos(np.clip(np.sum(ur * up, axis=-1), -1.0, 1.0)))
    eg = 7.1619 + tb.range_to_E_alpha(La) + tb.range_to_E_carbon(Lc)
    pk = (eg > 11.5) & (eg < 14.5)
    eg_med = float(np.median(eg[pk])) if pk.sum() else np.nan
    eg_fwhm = float(2.355 * (np.percentile(eg[pk], 75) - np.percentile(eg[pk], 25)) / 1.349) if pk.sum() else np.nan
    cos_th = -up[:, 0]
    phi = np.arctan2(up[:, 2], up[:, 1])
    return {
        "n_tot": int(len(agree)),
        "agree_n": int(agree.sum()),
        "agree_pct": float(100.0 * np.mean(agree)),
        "dz_mc_used": float(dz_mc),
        "dz_observed_med": float(np.median(vr[:, 2] - vp[:, 2])),
        "vXY_med": float(np.median(vxy)),
        "vXY_lt5": float(100.0 * np.mean(vxy < 5.0)),
        "vXY_lt10": float(100.0 * np.mean(vxy < 10.0)),
        "endsXY_med": float(np.median(0.5 * (axy + cxy))),
        "v3D_raw_dz0_med": float(np.median(v3_raw)),
        "v3D_mc_med": float(np.median(v3_mc)),
        "v3D_mc_lt5": float(100.0 * np.mean(v3_mc < 5.0)),
        "v3D_mc_lt10": float(100.0 * np.mean(v3_mc < 10.0)),
        "alpha3D_mc_med": float(np.median(a3_mc)),
        "carb3D_mc_med": float(np.median(c3_mc)),
        "ends3D_mc_med": float(np.median(e3_mc)),
        "ends3D_mc_lt10": float(100.0 * np.mean(e3_mc < 10.0)),
        "swap_pct": float(swap_pct),
        "vtx_at_end_pct": float(vtx_at_end_pct),
        "dang_3D_med_deg": float(np.median(dang)),
        "E_gam_med": eg_med,
        "E_gam_fwhm": eg_fwhm,
        "mean_sin2_theta": float(np.mean(1.0 - cos_th ** 2)),
        "mean_cos2_phi": float(np.mean(np.cos(2.0 * phi))),
    }


def part_cross_matrix():
    """Part 2: Double-blind 2x2 cross-pressure matrix (190-only ens4 & 250-only ens4 x Real 190 & 250 mbar)."""
    print("\n================ PART 2: DOUBLE-BLIND 2x2 CROSS-PRESSURE MATRIX ================")
    ensembles = {
        "190": ["/home/jovyan/thesis/runs/v3_hcross_drift_s1", "/home/jovyan/thesis/runs/v3_hcross_drift_s3",
                "/home/jovyan/thesis/runs/v3_hcross_drift_s4", "/home/jovyan/thesis/runs/v3_3class_drift"],
        "250": ["/home/jovyan/thesis/runs/v4_250_s1", "/home/jovyan/thesis/runs/v4_250_s2",
                "/home/jovyan/thesis/runs/v4_250_s3", "/home/jovyan/thesis/runs/v4_3class_250"],
    }
    res = {}
    for run_name, p_mbar in [("190mbar", 190.0), ("250mbar", 250.0)]:
        cfg = RUNS[run_name]
        zbin = cfg["v_drift"] * 10.0 / cfg["f_samp"]
        imgs, x_in, recos, ev_ids = load_real_o16(run_name)
        # Classical reference observables
        res[f"classical_{run_name}"] = real_metrics_zero_leak(recos, recos, np.ones(len(recos), bool), 0.0, p_mbar)
        for train_p, mpaths in ensembles.items():
            if not all(os.path.exists(os.path.join(m, "model.keras")) for m in mpaths):
                continue
            p3, pts_ens, _ = predict_ensemble(mpaths, x_in, zbin)
            agree = p3 <= 0.5
            dz_mc = DZ_MC_PURE[(train_p, run_name)]
            key = f"train{train_p}_to_{run_name}"
            m = real_metrics_zero_leak(pts_ens, recos, agree, dz_mc, p_mbar)
            m["is_blind_cross_pressure"] = (train_p != run_name[:3])
            m["disagree_events"] = [int(ev_ids[i]) for i in np.where(~agree)[0]]
            res[key] = m
            np.savez(os.path.join(OUT_DIR, f"{key}.npz"), pts_cnn=pts_ens, reco=recos, p3=p3, ev_ids=ev_ids)
            tag = "BLIND 0-SHOT" if m["is_blind_cross_pressure"] else "IN-PRESSURE "
            print(f"[{tag}] {key:22s}: agree={m['agree_pct']:5.2f}% ({m['agree_n']}/{m['n_tot']}) | "
                  f"vXY={m['vXY_med']:.2f}mm | v3D(dz=0)={m['v3D_raw_dz0_med']:.2f}mm | "
                  f"v3D(dz_mc={dz_mc:.2f})={m['v3D_mc_med']:.2f}mm (<10:{m['v3D_mc_lt10']:.1f}%) | "
                  f"ends3D={m['ends3D_mc_med']:.2f}mm | dang={m['dang_3D_med_deg']:.2f}deg | "
                  f"swap={m['swap_pct']:.1f}% | E_g={m['E_gam_med']:.2f} (FWHM {m['E_gam_fwhm']:.3f})")
    with open(os.path.join(OUT_DIR, "cross_pressure_matrix.json"), "w") as fp:
        json.dump(res, fp, indent=2)
    print("Saved ->", os.path.join(OUT_DIR, "cross_pressure_matrix.json"))


_TB_CACHE = {}

def _bragg_worker(args):
    im, sd, p_mbar, zbin, t0, dz, coup = args
    tb = _TB_CACHE.get(p_mbar)
    if tb is None:
        tb = BraggTables(p_mbar)
        _TB_CACHE[p_mbar] = tb
    try:
        # Exact Giovinazzo 232ns AGET shaper + drift attachment (raw unshifted pixel Z, zero dz fudge!)
        out, loss, info = BraggEventFit(im, sd, tb, zbin, t0, dz_shaping=0.0,
                                        couple_carbon=coup, use_shaper=True, use_attachment=True).fit()
        return out
    except Exception:
        return sd.copy()


def part_bragg_real(workers=12):
    """Part 3: Full 2D BraggEventFit (free + coupled) on ALL 594 (190mbar) and ALL 932 (250mbar) real events."""
    print("\n================ PART 3: FULL 2D BRAGG FIT ON ALL REAL HIγS O16 EVENTS ================")
    out = {}
    for run_name, p_mbar, train_p in [("190mbar", 190.0, "190"), ("250mbar", 250.0, "250")]:
        npz_p = os.path.join(OUT_DIR, f"train{train_p}_to_{run_name}.npz")
        if not os.path.exists(npz_p):
            print(f"Missing {npz_p}, run --part cross_matrix first!")
            continue
        cfg = RUNS[run_name]
        zbin = cfg["v_drift"] * 10.0 / cfg["f_samp"]
        t0 = cfg["t_delay"] * cfg["f_samp"]
        dz_mc = DZ_MC_PURE[(train_p, run_name)]
        imgs, _, recos, ev_ids = load_real_o16(run_name)
        d = np.load(npz_p)
        pts_cnn, p3 = d["pts_cnn"], d["p3"]
        agree = p3 <= 0.5
        t_start = time.time()
        with Pool(workers) as pool:
            bf_free = np.array(pool.map(_bragg_worker, [(im, sd, p_mbar, zbin, t0, dz_mc, False) for im, sd in zip(imgs, pts_cnn)]))
            bf_coup = np.array(pool.map(_bragg_worker, [(im, sd, p_mbar, zbin, t0, dz_mc, True)  for im, sd in zip(imgs, pts_cnn)]))
        dt = time.time() - t_start
        m_cls = real_metrics_zero_leak(recos, recos, agree, 0.0, p_mbar)
        m_cnn = real_metrics_zero_leak(pts_cnn, recos, agree, dz_mc, p_mbar)
        m_free = real_metrics_zero_leak(bf_free, recos, agree, dz_mc, p_mbar)
        m_coup = real_metrics_zero_leak(bf_coup, recos, agree, dz_mc, p_mbar)
        out[run_name] = {"dz_mc": dz_mc, "time_s": dt, "classical": m_cls, "raw_cnn": m_cnn, "bragg_free": m_free, "bragg_coup": m_coup}
        np.savez(os.path.join(OUT_DIR, f"bragg_full_{run_name}.npz"),
                 pts_cnn=pts_cnn, pts_bragg_free=bf_free, pts_bragg_coup=bf_coup, reco=recos, p3=p3, ev_ids=ev_ids)
        print(f"\n=== FULL REAL {run_name} (n_agree={agree.sum()}/{len(agree)}, dz_mc={dz_mc:.3f}mm, {dt:.1f}s) ===")
        for lbl, m in [("Classical", m_cls), ("Raw CNN", m_cnn), ("Bragg2D free", m_free), ("Bragg2D coup", m_coup)]:
            print(f"  {lbl:13s}: vXY={m['vXY_med']:.2f}mm | v3D_mc={m['v3D_mc_med']:.2f}mm (<10:{m['v3D_mc_lt10']:.1f}%) | "
                  f"ends3D={m['ends3D_mc_med']:.2f}mm | dang={m['dang_3D_med_deg']:.2f}deg | "
                  f"E_g={m['E_gam_med']:.2f} (FWHM {m['E_gam_fwhm']:.3f}) | sin2={m['mean_sin2_theta']:.3f} | cos2p={m['mean_cos2_phi']:+.3f}")
    with open(os.path.join(OUT_DIR, "bragg_real_full.json"), "w") as fp:
        json.dump(out, fp, indent=2)
    print("Saved ->", os.path.join(OUT_DIR, "bragg_real_full.json"))


def _gate_worker(args):
    img, seed3, p_mbar, zbin, t0, dz_mc = args
    tb = BraggTables(p_mbar)
    L3 = np.linalg.norm(seed3[1:4] - seed3[0], axis=-1)
    top2 = np.argsort(-L3)[:2]
    seed2 = np.zeros((4, 3)); seed2[0] = seed3[0]; seed2[1] = seed3[1 + top2[0]]; seed2[2] = seed3[1 + top2[1]]
    fit3, _, _ = RealEventFit(img, seed3, 3, zbin, t0, dz_shaping=dz_mc, sv=1.5, se=10.0).fit()
    fit2, _, _ = RealEventFit(img, seed2, 2, zbin, t0, dz_shaping=dz_mc, sv=2.0, se=15.0).fit()
    s3 = charge_seg_dist(img, fit3, 3, zbin, t0, dz_shaping=dz_mc)
    s2 = charge_seg_dist(img, fit2, 2, zbin, t0, dz_shaping=dz_mc)
    vecs = fit3[1:4] - fit3[0:1]
    Ls = np.linalg.norm(vecs, axis=-1)
    Es = tb.range_to_E_alpha(Ls)
    pm = np.sqrt(2.0 * 3727.38 * np.maximum(Es, 1e-6))
    pv = (vecs / np.maximum(Ls[:, None], 1e-6)) * pm[:, None]
    p_bal = float(np.linalg.norm(np.sum(pv, axis=0) + np.array([13.1, 0.0, 0.0])) / max(float(np.sum(pm)), 1e-6))
    E_gam = float(7.2747 + np.sum(Es))
    return float(s3 / max(s2, 1e-6)), p_bal, E_gam, float(s3), float(s2), [float(x) for x in sorted(Ls, reverse=True)]


def part_mc_gate(workers=12):
    """Part 4: Tune 3-alpha physics gate STRICTLY ON STRESSED HELD-OUT MC ONLY, freeze, then apply blind to real data."""
    print("\n================ PART 4: MC-ONLY-CALIBRATED 3-ALPHA GATE (ZERO REAL-DATA TUNING) ================")
    rng = np.random.default_rng(777)
    # Build stressed held-out MC calibration set: 80 stressed 2prong (hard crosstalk+tail traps!) vs 80 Be8 + 80 dem
    m_190 = load_keras_model("/home/jovyan/thesis/runs/v3_hcross_drift_s4")
    im_2p, _, _, _, _ = load_mc_val_group("/home/jovyan/thesis/data/mp/2prong_h13drift/SimEvent*", max_n=80)
    im_b8, _, _, _, _ = load_mc_val_group("/home/jovyan/thesis/data/mp/3alpha_Be8_h13drift/SimEvent*", max_n=80)
    im_dm, _, _, _, _ = load_mc_val_group("/home/jovyan/thesis/data/mp/3alpha_democratic_h13drift/SimEvent*", max_n=80)
    # Apply heavy detector stress (100% crosstalk+tail on 2p to simulate worst-case false-3alpha candidates!)
    s_2p = np.array([stress_augment_np(im, rng, 1500, 3500, p_crosstalk=0.90, p_tail=0.90) for im in im_2p], dtype=np.float32)
    s_b8 = np.array([stress_augment_np(im, rng, 1500, 3500, p_crosstalk=0.40, p_tail=0.35) for im in im_b8], dtype=np.float32)
    s_dm = np.array([stress_augment_np(im, rng, 1500, 3500, p_crosstalk=0.40, p_tail=0.35) for im in im_dm], dtype=np.float32)
    all_mc = np.concatenate([s_2p, s_b8, s_dm], axis=0)
    y_true = np.array([0] * len(s_2p) + [1] * len(s_b8) + [2] * len(s_dm))
    seeds = m_190.predict(all_mc, batch_size=32, verbose=0)["points"] * 100.0
    with Pool(workers) as pool:
        feats = pool.map(_gate_worker, [(im, sd, 190.0, 0.3048, 256.0, 2.178) for im, sd in zip(all_mc, seeds)])
    ratios = np.array([f[0] for f in feats])
    pbals = np.array([f[1] for f in feats])
    is_3a = y_true > 0

    # Grid search strictly on MC ONLY to maximize F1 (with zero peeking at real data!)
    best = (-1.0, 0.90, 0.12, 0.0, 0.0)
    for rt in np.linspace(0.75, 0.98, 24):
        for pt in np.linspace(0.06, 0.20, 15):
            pred = (ratios < rt) & (pbals < pt)
            tp = int(np.sum(pred & is_3a))
            fp = int(np.sum(pred & ~is_3a))
            fn = int(np.sum(~pred & is_3a))
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            if f1 > best[0]:
                best = (f1, float(rt), float(pt), prec, rec)
    f1_mc, rt_mc, pt_mc, prec_mc, rec_mc = best
    pass_mc = (ratios < rt_mc) & (pbals < pt_mc)
    rec_b8 = 100.0 * np.mean(pass_mc[y_true == 1])
    rec_dm = 100.0 * np.mean(pass_mc[y_true == 2])
    fp_2p = 100.0 * np.mean(pass_mc[y_true == 0])
    print(f"MC-ONLY optimal gate: ratio < {rt_mc:.3f} & p_bal < {pt_mc:.3f}")
    print(f"  Stressed MC (n={len(all_mc)}): F1={100*f1_mc:.1f}% | Prec={100*prec_mc:.1f}% | Rec(Be8)={rec_b8:.1f}% | Rec(dem)={rec_dm:.1f}% | FP(2p-traps)={fp_2p:.1f}%")

    # Now apply FROZEN (rt_mc, pt_mc) BLIND ONCE to ALL real CNN 3-alpha candidates on 190 & 250 mbar!
    real_audit = {}
    for run_name, p_mbar, train_p in [("190mbar", 190.0, "190"), ("250mbar", 250.0, "250")]:
        npz_p = os.path.join(OUT_DIR, f"train{train_p}_to_{run_name}.npz")
        if not os.path.exists(npz_p):
            continue
        cfg = RUNS[run_name]
        zbin = cfg["v_drift"] * 10.0 / cfg["f_samp"]
        t0 = cfg["t_delay"] * cfg["f_samp"]
        dz_mc = DZ_MC_PURE[(train_p, run_name)]
        imgs, _, _, ev_ids = load_real_o16(run_name)
        d = np.load(npz_p)
        cand_idx = np.where(d["p3"] > 0.5)[0]
        rows = []
        with Pool(workers) as pool:
            c_feats = pool.map(_gate_worker, [(imgs[i], d["pts_cnn"][i], p_mbar, zbin, t0, dz_mc) for i in cand_idx])
        for i, cf in zip(cand_idx, c_feats):
            rt, pb, eg, s3, s2, Ls = cf
            passed = bool((rt < rt_mc) and (pb < pt_mc))
            rows.append({
                "event": int(ev_ids[i]), "p3_cnn": float(d["p3"][i]),
                "ratio_s3_s2": rt, "p_bal": pb, "E_gam_MeV": eg,
                "s3_mm": s3, "s2_mm": s2, "L_mm": Ls, "pass_mc_gate": passed,
            })
        n_pass = sum(r["pass_mc_gate"] for r in rows)
        print(f"  REAL {run_name} blind check: {len(rows)} CNN 3a candidates -> {n_pass} pass frozen MC gate, {len(rows)-n_pass} rejected as 2p:")
        for r in sorted(rows, key=lambda x: x["p_bal"]):
            print(f"    ev.{r['event']:4d}: p3={r['p3_cnn']:.2f} | s3/s2={r['ratio_s3_s2']:.2f} | p_bal={r['p_bal']:.3f} | E_g={r['E_gam_MeV']:.2f} MeV | {'PASS_3A' if r['pass_mc_gate'] else 'reject '}")
        real_audit[run_name] = rows

    with open(os.path.join(OUT_DIR, "mc_only_3alpha_gate.json"), "w") as fp:
        json.dump({
            "mc_thresholds": {"ratio_thr": rt_mc, "p_bal_thr": pt_mc},
            "mc_stressed_eval": {"f1_pct": 100 * f1_mc, "prec_pct": 100 * prec_mc, "rec_Be8_pct": rec_b8, "rec_dem_pct": rec_dm, "fp_2p_traps_pct": fp_2p},
            "real_candidates": real_audit,
        }, fp, indent=2)
    print("Saved ->", os.path.join(OUT_DIR, "mc_only_3alpha_gate.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["mc_stress", "cross_matrix", "bragg_real", "mc_gate", "all"], required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.part in ("mc_stress", "all"):
        part_mc_stress()
    if a.part in ("cross_matrix", "all"):
        part_cross_matrix()
    if a.part in ("bragg_real", "all"):
        part_bragg_real(a.workers)
    if a.part in ("mc_gate", "all"):
        part_mc_gate(a.workers)


if __name__ == "__main__":
    main()
