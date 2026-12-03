#!/usr/bin/env python3
"""Evaluate 3-class reaction-aware CNN (p+15N / alpha+12C / 3alpha) on ALL 3,852 UNFILTERED HIγS events!

Cross-checks image-only CNN reaction classification (zero gain table / zero total charge!) against
the independent gainTable energy E_pos (proton peak < 2 MeV vs O16(g,a)C12 peak 5-7 MeV).
"""
import argparse, glob, json, os, sys
import numpy as np
import uproot

sys.path.insert(0, "/home/jovyan/ELITPC/TPCReco/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/tpcreco_devel_AK/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/thesis/tools")
from eval_higs_v2 import RUNS, load_keras_model, eval_points, charge_seg_dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--run", choices=["190mbar", "250mbar"], default="190mbar")
    p.add_argument("--mc-zbin", type=float, default=None, help="MC z_mm_per_cell (default: auto from args.json or 0.3048)")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    mc_zbin = a.mc_zbin
    if mc_zbin is None:
        args_p = os.path.join(os.path.dirname(a.model), "args.json")
        if os.path.exists(args_p):
            mc_zbin = float(json.load(open(args_p)).get("z_mm_per_cell", 0.3048))
        else:
            mc_zbin = 0.3048

    cfg = RUNS[a.run]
    zbin = cfg["v_drift"] * 10.0 / cfg["f_samp"]
    t0 = cfg["t_delay"] * cfg["f_samp"]

    root_p = os.path.join(cfg["dir"], cfg["root"])
    f = uproot.open(root_p)
    q_arr = f["MLData"]["hitCharge"].array(library="np")
    e_pos = np.array([np.sum(x[x > 0]) / cfg["gain"] for x in q_arr])

    import mltree_tfrecord as mt
    shards = sorted(glob.glob(os.path.join(cfg["dir"], "TFRecord", "*.tfrecord.gz")))
    ds = mt.load_dataset(shards, normalise=None, target="reco", keep_info=True)
    imgs, recos, n_recos = [], [], []
    for item in ds:
        imgs.append(item["image"].numpy())
        recos.append(item["target"].numpy().T)
        n_recos.append(int(item["n_reco_segments"].numpy()))
    imgs = np.array(imgs, dtype=np.float32)
    recos = np.array(recos, dtype=np.float32)
    n_recos = np.array(n_recos, dtype=np.int32)

    x_in = np.maximum(imgs, 0.0)
    mx = np.maximum(x_in.max(axis=(1, 2, 3), keepdims=True), 1e-6)
    x_in = x_in / mx

    m = load_keras_model(a.model)
    out = m.predict(x_in, batch_size=32, verbose=0)
    logits = np.asarray(out["n_tracks"])  # (N, 3): 0=proton, 1=alpha+C12, 2=3alpha
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = ex / ex.sum(axis=1, keepdims=True)
    cls = np.argmax(probs, axis=1)
    pts = out["points"] * 100.0
    if abs(zbin - mc_zbin) > 1e-4:
        pts[..., 2] = pts[..., 2] * (zbin / mc_zbin)

    names = ["p+15N", "a+12C", "3alpha"]
    print(f"\n=== 3-CLASS UNFILTERED {a.run} (N = {len(imgs)} events, image-only, NO gain table!) ===")
    bins = [
        ("E < 2.0 MeV (protons)", e_pos < 2.0),
        (f"2.0 <= E < {cfg['e_lo']} MeV (mid)", (e_pos >= 2.0) & (e_pos < cfg["e_lo"])),
        (f"{cfg['e_lo']} <= E < {cfg['e_hi']} MeV (O16->a+C)", (e_pos >= cfg["e_lo"]) & (e_pos < cfg["e_hi"])),
        ("E >= 7.0 MeV (high)", e_pos >= 7.0),
    ]
    tbl = {}
    for lbl, mask in bins:
        n = int(mask.sum())
        c = [int(np.sum(cls[mask] == k)) for k in range(3)]
        pct = [100.0 * v / max(n, 1) for v in c]
        print(f"  {lbl:32s}: n={n:4d} | p+15N: {c[0]:4d} ({pct[0]:5.1f}%) | a+12C: {c[1]:4d} ({pct[1]:5.1f}%) | 3alpha: {c[2]:4d} ({pct[2]:5.1f}%)")
        tbl[lbl] = {"n": n, "counts": dict(zip(names, c)), "pct": dict(zip(names, pct))}

    # Binary proton vs alpha+C12 separation purity on (E<2 vs E in [e_lo, e_hi))
    p_mask = e_pos < 2.0
    o_mask = (e_pos >= cfg["e_lo"]) & (e_pos < cfg["e_hi"])
    p_recall = 100.0 * np.mean(cls[p_mask] == 0)
    o_non_proton = 100.0 * np.mean(cls[o_mask] != 0)
    o_alpha = 100.0 * np.mean(cls[o_mask] == 1)
    print(f"\n  Proton recall (E<2 -> p+15N)           : {p_recall:.2f}% ({np.sum(cls[p_mask]==0)}/{p_mask.sum()})")
    print(f"  O16 rejection of proton (E in O16 != p): {o_non_proton:.2f}% ({np.sum(cls[o_mask]!=0)}/{o_mask.sum()})")
    print(f"  O16 exact a+12C class                  : {o_alpha:.2f}% ({np.sum(cls[o_mask]==1)}/{o_mask.sum()})")

    # Also evaluate 3D coordinates on the O16 peak!
    o_idx = np.where(o_mask & (n_recos == 2))[0]
    n_pred_o = np.where(cls[o_idx] == 2, 3, 2)
    res_o, _, _, _ = eval_points(f"3-class CNN on {a.run} O16", pts[o_idx], recos[o_idx], n_pred_o, imgs[o_idx], zbin, t0, cfg["dz_shaping"], compute_seg_dist=True)

    # Check reconstructed proton track length & seg_dist on E < 2 MeV!
    p_idx = np.where(p_mask & (cls == 0))[0]
    Lp0 = np.linalg.norm(pts[p_idx, 1] - pts[p_idx, 0], axis=-1)
    Lp1 = np.linalg.norm(pts[p_idx, 2] - pts[p_idx, 0], axis=-1)
    print(f"\n  Reconstructed protons (n={len(p_idx)}): med L_proton = {np.median(np.maximum(Lp0, Lp1)):.1f} mm, med L_N15 = {np.median(np.minimum(Lp0, Lp1)):.1f} mm")

    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as fp:
            json.dump({
                "run": a.run, "model": a.model, "bins": tbl,
                "proton_recall_pct": float(p_recall),
                "o16_non_proton_pct": float(o_non_proton),
                "o16_alpha_pct": float(o_alpha),
                "o16_coords": res_o,
                "proton_L_med_mm": float(np.median(np.maximum(Lp0, Lp1))),
                "n15_L_med_mm": float(np.median(np.minimum(Lp0, Lp1))),
            }, fp, indent=2)
        np.savez(a.out.replace(".json", ".npz"), e_pos=e_pos, probs=probs, cls=cls, pts=pts, reco=recos, n_reco=n_recos)
        print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
