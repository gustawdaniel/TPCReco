#!/usr/bin/env python3
"""Nuclear physics kinematics analysis on real HIγS 2022 data (190 mbar & 250 mbar):
  1. Reconstructed E_gamma = Q + E_alpha(L_alpha) + E_C12(L_C12), cos(theta_beam), phi_pol
     comparing Classical TPCReco vs Flagship CNN v3 vs CNN v3 + 3D EventFit.
  2. Full 3D 3-prong reconstruction & kinematics verification (L1,L2,L3, E_gamma, momentum balance,
     seg_dist vs broken 2-prong classical reco) of the REAL C12(gamma, 3alpha) stars discovered by CNN!
"""
import glob, itertools, json, os, sys
import numpy as np
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/jovyan/ELITPC/TPCReco/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/tpcreco_devel_AK/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/thesis/tools")
from eval_higs_v2 import RUNS, RealEventFit, charge_seg_dist, load_keras_model, to_sz

RES_DIR = "/home/jovyan/tpcreco_devel_AK/resources"
OUT_DIR = "/home/jovyan/thesis/results"


def load_range_table(fname, pressure_mbar):
    """Load (E_MeV, R_mm) table at 250 mbar CO2 and scale range linearly by 250 / pressure_mbar."""
    dat = np.loadtxt(os.path.join(RES_DIR, fname), comments="#")
    E = dat[:, 0]
    R = dat[:, 1] * (250.0 / pressure_mbar)
    order = np.argsort(R)
    return R[order], E[order]


def range_to_E(L_mm, R_tab, E_tab):
    return np.interp(np.clip(L_mm, 0.0, R_tab[-1]), R_tab, E_tab)


def analyze_o16_physics(run_name, npz_path, pressure_mbar):
    d = np.load(npz_path)
    agree = d["n_pred"] == 2
    Ra, Ea = load_range_table("range_corr_thr_1keV_alpha_10MeV_CO2_250mbar.dat", pressure_mbar)
    Rc, Ec = load_range_table("range_corr_thr_1keV_12C_5MeV_CO2_250mbar.dat", pressure_mbar)
    Q_O16 = 7.1619  # MeV

    out = {"run": run_name, "n_agree": int(agree.sum()), "n_tot": int(len(agree))}
    for label, pts in [("classical", d["reco"][agree]), ("cnn_v3", d["pts_cnn"][agree]), ("cnn_fit", d["pts_fit"][agree])]:
        v = pts[:, 0]
        v0, v1 = pts[:, 1] - v, pts[:, 2] - v
        l0, l1 = np.linalg.norm(v0, axis=-1), np.linalg.norm(v1, axis=-1)
        is0 = l0 >= l1
        va = np.where(is0[:, None], v0, v1)
        vc = np.where(is0[:, None], v1, v0)
        La = np.maximum(l0, l1)
        Lc = np.minimum(l0, l1)
        Ea_v = range_to_E(La, Ra, Ea)
        Ec_v = range_to_E(Lc, Rc, Ec)
        E_gam = Q_O16 + Ea_v + Ec_v
        # Beam is along X axis in ELITPC detector frame (EulerAnglesNominal: phi=-pi/2, theta=pi/2 -> beam along -X)
        u_a = va / np.maximum(La[:, None], 1e-6)
        cos_th = -u_a[:, 0]                     # polar angle wrt beam (-X)
        phi = np.degrees(np.arctan2(u_a[:, 2], u_a[:, 1]))  # azimuth in YZ plane (E-field polarization plane!)
        # Robust peak stats in [12.0, 14.2] MeV
        pk = (E_gam > 12.0) & (E_gam < 14.2)
        eg_med = float(np.median(E_gam[pk])) if pk.sum() else float(np.median(E_gam))
        eg_iqr = float(np.percentile(E_gam[pk], 75) - np.percentile(E_gam[pk], 25)) if pk.sum() else np.nan
        eg_sig = eg_iqr / 1.349
        # E1/E2 check: <sin^2 theta> = 1 - <cos^2 theta> (isotropic = 0.667, pure E1 sin^2 = 0.800)
        mean_sin2 = float(np.mean(1.0 - cos_th ** 2))
        # Polarization check: <cos(2*phi)> (zero for unpolarized, non-zero for linearly polarized HIγS gamma beam!)
        mean_cos2phi = float(np.mean(np.cos(2.0 * np.radians(phi))))
        out[label] = {
            "L_a_med": float(np.median(La)),
            "L_C_med": float(np.median(Lc)),
            "E_gam_med": eg_med,
            "E_gam_sig_MeV": float(eg_sig),
            "E_gam_fwhm_MeV": float(2.355 * eg_sig),
            "mean_sin2_theta": mean_sin2,
            "mean_cos2_phi": mean_cos2phi,
        }
        print(f"  [{run_name} {label:9s}] L_a={np.median(La):5.1f} mm, L_C={np.median(Lc):4.1f} mm | "
              f"E_γ={eg_med:.3f} MeV (σ={eg_sig:.3f}, FWHM={2.355*eg_sig:.3f} MeV) | "
              f"<sin²θ>={mean_sin2:.3f} | <cos2φ>={mean_cos2phi:+.3f}")
    return out


def reconstruct_real_3alpha_stars():
    """Run flagship v3 ensemble (s1+s3+s4) + 3-prong EventFit on the REAL C12(gamma, 3alpha) stars!"""
    models = [load_keras_model(f"/home/jovyan/thesis/runs/v3_hcross_drift_{s}/model.keras") for s in ("s1", "s3", "s4")]
    import mltree_tfrecord as mt

    targets = [
        ("250mbar", 250.0, [92, 364, 391, 2122, 2234, 2301, 2521]),
        ("190mbar", 190.0, [2741, 3140]),
    ]
    results = []
    fig_rows = []
    for run_name, p_mbar, ev_list in targets:
        cfg = RUNS[run_name]
        zbin = cfg["v_drift"] * 10.0 / cfg["f_samp"]
        t0 = cfg["t_delay"] * cfg["f_samp"]
        dz_sh = 1.76 if run_name == "250mbar" else 2.36
        Ra, Ea = load_range_table("range_corr_thr_1keV_alpha_10MeV_CO2_250mbar.dat", p_mbar)

        # Load E_pos from ROOT
        rf = uproot.open(os.path.join(cfg["dir"], cfg["root"]))["MLData"]
        q_arr = rf["hitCharge"].array(library="np")
        e_pos = np.array([np.sum(x[x > 0]) / cfg["gain"] for x in q_arr])

        shards = sorted(glob.glob(os.path.join(cfg["dir"], "TFRecord", "*.tfrecord.gz")))
        ds = mt.load_dataset(shards, normalise=None, target="reco", keep_info=True)
        ev_set = set(ev_list)
        imgs_d, recos_d = {}, {}
        for idx, item in enumerate(ds):
            if idx in ev_set:
                imgs_d[idx] = item["image"].numpy()
                recos_d[idx] = item["target"].numpy().T

        print(f"\n=== 3D RECONSTRUCTION OF REAL C12(gamma, 3alpha) STARS ({run_name}) ===")
        for ev in ev_list:
            img = imgs_d[ev]
            reco = recos_d[ev]
            x_in = np.maximum(img, 0.0)
            x_in = (x_in / max(float(x_in.max()), 1e-6))[None]
            all_pts, all_p3 = [], []
            for m in models:
                out = m.predict(x_in, verbose=0)
                nt = out["n_tracks"][0]
                ex = np.exp(nt - nt.max())
                all_p3.append(float((ex / ex.sum())[-1]))
                pts = out["points"][0] * 100.0
                if run_name == "250mbar":
                    cell = (pts[:, 2] / 7.62 + 10.24) * 25.0
                    pts[:, 2] = (cell / cfg["f_samp"] - cfg["t_delay"]) * cfg["v_drift"] * 10.0
                all_pts.append(pts)
            # Align 3 ends to model 0
            ref = all_pts[0]
            aligned = [ref]
            for pts in all_pts[1:]:
                best_p, best_d = (0, 1, 2), 1e9
                for perm in itertools.permutations(range(3)):
                    dd = sum(np.linalg.norm(pts[1 + perm[k]] - ref[1 + k]) for k in range(3))
                    if dd < best_d:
                        best_d, best_p = dd, perm
                ap = pts.copy()
                ap[1:4] = pts[[1 + best_p[0], 1 + best_p[1], 1 + best_p[2]]]
                aligned.append(ap)
            seed = np.median(aligned, axis=0)
            p3_mean = float(np.mean(all_p3))

            # 3-prong 3D EventFit!
            fit_pts, _, _ = RealEventFit(img, seed, 3, zbin, t0, dz_shaping=dz_sh, sv=1.5, se=10.0).fit()
            seg_3 = charge_seg_dist(img, fit_pts, 3, zbin, t0, dz_shaping=dz_sh)
            seg_2_reco = charge_seg_dist(img, reco, 2, zbin, t0, dz_shaping=0.0)

            # 3-alpha kinematics!
            v = fit_pts[0]
            vecs = fit_pts[1:4] - v[None, :]
            Ls = np.linalg.norm(vecs, axis=-1)
            Es = range_to_E(Ls, Ra, Ea)
            E_kin = float(np.sum(Es))
            E_gam = 7.2747 + E_kin
            # Non-relativistic alpha momenta (p_i = sqrt(2 m_a E_i) * u_i, m_a = 3727.38 MeV/c^2)
            m_a = 3727.38
            p_mags = np.sqrt(2.0 * m_a * np.maximum(Es, 1e-6))
            p_vecs = (vecs / np.maximum(Ls[:, None], 1e-6)) * p_mags[:, None]
            # Subtract tiny gamma momentum p_gamma = 13.1 MeV/c along -X
            p_tot = np.sum(p_vecs, axis=0) + np.array([13.1, 0.0, 0.0])
            p_bal = float(np.linalg.norm(p_tot) / np.sum(p_mags))
            # Check pairwise 8Be relative energy E_rel = (p_i - p_j)^2 / (4 m_a)
            erels = []
            for i, j in [(0, 1), (0, 2), (1, 2)]:
                dp = p_vecs[i] - p_vecs[j]
                erels.append(float(np.dot(dp, dp) / (4.0 * m_a)))
            min_be8 = min(erels)
            print(f"  {run_name} ev {ev:4d} (p3={p3_mean:.3f}, E_q={e_pos[ev]:.2f} MeV): "
                  f"L=({Ls[0]:4.1f}, {Ls[1]:4.1f}, {Ls[2]:4.1f}) mm | E_kin={E_kin:.2f} -> E_γ={E_gam:.2f} MeV | "
                  f"|Σp|/Σ|p|={p_bal:.2f} | min E_Be8={min_be8:.2f} MeV | seg_dist: 3α={seg_3:.2f} vs klas.2p={seg_2_reco:.2f} mm")
            rec = {
                "run": run_name, "event": ev, "p3": p3_mean, "E_charge_MeV": float(e_pos[ev]),
                "L_mm": [float(x) for x in Ls], "E_alpha_MeV": [float(x) for x in Es],
                "E_kin_MeV": E_kin, "E_gamma_MeV": E_gam, "mom_imbalance": p_bal,
                "min_Be8_Erel_MeV": min_be8, "seg_dist_3alpha_mm": float(seg_3), "seg_dist_reco2p_mm": float(seg_2_reco),
            }
            results.append(rec)
            if ev in (2301, 391, 92, 3140):
                fig_rows.append((run_name, ev, img, fit_pts, reco, zbin, t0, dz_sh, rec))

    # Plot the 4 showcase stars WITH our 3D CNN+EventFit segments overlaid on U/V/W!
    fig, axes = plt.subplots(len(fig_rows), 3, figsize=(12.6, 9.4), dpi=140)
    for r, (rn, ev, img, fpts, rpts, zbin, t0, dz_sh, rec) in enumerate(fig_rows):
        sz_fit = to_sz(fpts[:4])  # (4, 3, 2)
        for c in range(3):
            ax = axes[r, c]
            q = np.maximum(img[:, :, c], 0.0)
            thr = 0.015 * q.max()
            rr, cc = np.nonzero(q > thr)
            ax.scatter(cc, rr, c=np.log1p(q[rr, cc]), s=4.5, cmap="inferno", linewidths=0, alpha=0.85)
            # Draw 3-prong reconstructed segments!
            s_v = sz_fit[0, c, 0] / 1.5
            t_v = (sz_fit[0, c, 1] + dz_sh) / zbin + t0
            for k, col_l in enumerate(["#22d3ee", "#4ade80", "#f472b6"]):
                s_e = sz_fit[1 + k, c, 0] / 1.5
                t_e = (sz_fit[1 + k, c, 1] + dz_sh) / zbin + t0
                ax.plot([t_v, t_e], [s_v, s_e], color=col_l, lw=2.0, alpha=0.95)
            ax.scatter([t_v], [s_v], color="white", edgecolor="black", s=45, zorder=5)
            ax.set_xlim(max(0, cc.min() - 10), min(512, cc.max() + 10))
            ax.set_ylim(max(0, rr.min() - 8), min(256, rr.max() + 8))
            ax.grid(alpha=0.2)
            if r == 0:
                ax.set_title(f"Rzut {['U', 'V', 'W'][c]}", fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{rn} • ev. {ev}\nE_γ={rec['E_gamma_MeV']:.2f} MeV\nseg={rec['seg_dist_3alpha_mm']:.2f} vs {rec['seg_dist_reco2p_mm']:.2f} mm", fontsize=8.0)
            if r == len(fig_rows) - 1:
                ax.set_xlabel("komórka czasu")
            ax.tick_params(labelsize=7.8)
    fig.suptitle("Rekonstrukcja 3D (CNN v3 + 3-ramienny EventFit) prawdziwych gwiazd $^{12}$C($\\gamma$,3$\\alpha$) w danych HIγS 2022", fontsize=11.5, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.97], h_pad=1.1, w_pad=0.7)
    out_png = os.path.join(OUT_DIR, "figs_2026-12-03", "fig3_real_3alpha_reconstructed.png")
    plt.savefig(out_png, dpi=140)
    plt.close(fig)
    print("Saved overlaid 3-alpha 3D figure ->", out_png)
    return results


def main():
    print("=== 1. O16(gamma, alpha)C12 NUCLEAR PHYSICS KINEMATICS ===")
    p190 = analyze_o16_physics("190mbar", os.path.join(OUT_DIR, "eval_v3_ens4_fit_190.npz"), 190.0)
    p250 = analyze_o16_physics("250mbar", os.path.join(OUT_DIR, "eval_v3_ens4_fit_250.npz"), 250.0)
    stars = reconstruct_real_3alpha_stars()
    with open(os.path.join(OUT_DIR, "physics_higs_summary.json"), "w") as fp:
        json.dump({"o16_190mbar": p190, "o16_250mbar": p250, "real_3alpha_stars": stars}, fp, indent=2)
    print("\nSaved -> /home/jovyan/thesis/results/physics_higs_summary.json")


if __name__ == "__main__":
    main()
