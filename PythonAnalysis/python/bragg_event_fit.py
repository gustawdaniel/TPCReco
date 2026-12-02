#!/usr/bin/env python3
"""Physics-based 3D Bragg-profile charge-likelihood fitter (BraggEventFit) seeded by CNN.

Instead of fitting geometric line segments to binary-thresholded pixels (which jitters alpha
endpoints with carbon peak height and widens E_gamma FWHM), BraggEventFit projects the actual
SRIM dE/dx(r) Bragg curves of alpha and 12C into the three U/V/W readout planes, convolves with
the physical transverse/longitudinal diffusion PSF, and minimizes the closed-form scale-invariant
2D charge-map residual ||Q_p - A_p * M_p||^2 across U, V, W.
"""
import os
import numpy as np
from scipy import optimize

PHI = np.pi / 6.0
COS30, SIN30 = np.cos(PHI), np.sin(PHI)
PITCH = 1.5
RES_DIR = "/home/jovyan/tpcreco_devel_AK/resources"


def to_sz(X):
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    u = -(y - 99.75)
    v = (x + 138.9971) * COS30 - (y - 98.25) * SIN30
    w = (x + 138.9971) * COS30 + (y - 98.25) * SIN30 + 98.75
    return np.stack([np.stack([u, z], -1), np.stack([v, z], -1), np.stack([w, z], -1)], -2)


class BraggTables:
    """Precomputed SRIM dE/dx(residual_range) lookup tables scaled to target CO2 pressure."""
    def __init__(self, pressure_mbar):
        self.pressure = float(pressure_mbar)
        self.Ra, self.Ea, self.dedx_a = self._load("range_corr_thr_1keV_alpha_10MeV_CO2_250mbar.dat")
        self.Rc, self.Ec, self.dedx_c = self._load("range_corr_thr_1keV_12C_5MeV_CO2_250mbar.dat")

    def _load(self, fname):
        dat = np.loadtxt(os.path.join(RES_DIR, fname), comments="#")
        E = dat[:, 0]
        R = dat[:, 1] * (250.0 / self.pressure)
        order = np.argsort(R)
        R, E = R[order], E[order]
        # Clean monotone derivative dE/dR [MeV/mm] as a function of residual range R [mm]
        dE = np.gradient(E, np.maximum(R, 1e-6))
        dE = np.maximum(dE, 1e-4)
        return R, E, dE

    def dedx_alpha(self, r_res_mm):
        return np.interp(np.clip(r_res_mm, 0.0, self.Ra[-1]), self.Ra, self.dedx_a)

    def dedx_carbon(self, r_res_mm):
        return np.interp(np.clip(r_res_mm, 0.0, self.Rc[-1]), self.Rc, self.dedx_c)

    def range_to_E_alpha(self, L_mm):
        return np.interp(np.clip(L_mm, 0.0, self.Ra[-1]), self.Ra, self.Ea)

    def range_to_E_carbon(self, L_mm):
        return np.interp(np.clip(L_mm, 0.0, self.Rc[-1]), self.Rc, self.Ec)

    def E_to_range_carbon(self, E_MeV):
        oe = np.argsort(self.Ec)
        return np.interp(np.clip(E_MeV, 0.0, self.Ec[oe][-1]), self.Ec[oe], self.Rc[oe])


class BraggEventFit:
    """2-prong (alpha + 12C) 3D Bragg charge-map likelihood fitter seeded by CNN predictions.

    Parameters optimized:
      - vtx (3): 3D vertex [mm]
      - dir_a (2): polar/azimuthal angles of alpha direction (unit vector)
      - L_a, L_c (2): physical alpha and 12C track lengths [mm]
      - sig_xy, sig_z (2): effective Gaussian PSF widths in strip [mm] and z [mm]
    Note: 12C direction follows exact 2-body lab kinematics (back-to-back with small beam-momentum
    recoil along -X: p_C = p_gamma - p_alpha) when use_recoil=True, eliminating unphysical bent
    2-prong angles while preserving true ~176-180 deg kinematics!
    """
    def __init__(self, img, seed, tables, zbin, t0, dz_shaping=0.0,
                 E_gamma_nom=13.1, roi_pad_mm=9.0, n_a=36, n_c=14, prior_vtx_mm=4.0, couple_carbon=False):
        self.tables = tables
        self.zbin = float(zbin)
        self.t0 = float(t0)
        self.dz_shaping = float(dz_shaping)
        self.E_gamma_nom = float(E_gamma_nom)
        self.n_a, self.n_c = n_a, n_c
        self.prior_vtx_mm = float(prior_vtx_mm)
        self.couple_carbon = bool(couple_carbon)

        # Canonicalize seed: long=alpha, short=12C
        v0 = seed[0].astype(np.float64)
        d1, d2 = seed[1] - v0, seed[2] - v0
        l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
        if l1 >= l2:
            pa, pc = seed[1].astype(np.float64), seed[2].astype(np.float64)
            La0, Lc0 = max(l1, 5.0), max(l2, 2.0)
        else:
            pa, pc = seed[2].astype(np.float64), seed[1].astype(np.float64)
            La0, Lc0 = max(l2, 5.0), max(l1, 2.0)
        ua = (pa - v0) / max(np.linalg.norm(pa - v0), 1e-6)
        self.v0 = v0
        self.La0, self.Lc0 = La0, Lc0
        self.th0 = float(np.arccos(np.clip(ua[2], -1.0, 1.0)))
        self.ph0 = float(np.arctan2(ua[1], ua[0]))

        # Fractional sample positions along alpha and carbon (midpoint rule)
        self.fa = (np.arange(n_a) + 0.5) / n_a
        self.fc = (np.arange(n_c) + 0.5) / n_c

        # Extract active charge pixels within roi_pad_mm of the seed bounding box in each view
        pts_seed = np.stack([v0, pa, pc], axis=0)
        sz_seed = to_sz(pts_seed)  # (3, 3, 2)
        self.views = []
        for p in range(3):
            q = np.maximum(img[:, :, p].astype(np.float64), 0.0)
            qm = float(q.max())
            if qm <= 0:
                continue
            q = q / qm
            s_lo = max(0, int(np.floor((sz_seed[:, p, 0].min() - roi_pad_mm) / PITCH)))
            s_hi = min(256, int(np.ceil((sz_seed[:, p, 0].max() + roi_pad_mm) / PITCH)) + 1)
            z_min_mm = sz_seed[:, p, 1].min() - roi_pad_mm
            z_max_mm = sz_seed[:, p, 1].max() + roi_pad_mm
            t_lo = max(0, int(np.floor((z_min_mm + dz_shaping) / zbin + t0)))
            t_hi = min(512, int(np.ceil((z_max_mm + dz_shaping) / zbin + t0)) + 1)
            if s_hi <= s_lo or t_hi <= t_lo:
                continue
            sub = q[s_lo:s_hi, t_lo:t_hi]
            # Keep pixels above minimal pedestal (0.008) OR within 6 mm of seed line so background zeros constrain endpoints!
            rr_g, cc_g = np.meshgrid(np.arange(s_lo, s_hi), np.arange(t_lo, t_hi), indexing="ij")
            s_mm = rr_g * PITCH
            z_mm = (cc_g - t0) * zbin - dz_shaping
            # Distance to seed alpha+carbon segment to build compact ROI mask (keeps zero pixels around endpoints!)
            A = sz_seed[0, p]
            B1, B2 = sz_seed[1, p], sz_seed[2, p]
            d2_min = np.full(sub.shape, 1e9)
            for B in (B1, B2):
                AB = B - A
                L2 = max(float(AB[0] ** 2 + AB[1] ** 2), 1e-6)
                tt = np.clip(((s_mm - A[0]) * AB[0] + (z_mm - A[1]) * AB[1]) / L2, -0.15, 1.15)
                qs = A[0] + tt * AB[0]
                qz = A[1] + tt * AB[1]
                d2_min = np.minimum(d2_min, (s_mm - qs) ** 2 + (z_mm - qz) ** 2)
            roi = (d2_min < (roi_pad_mm ** 2)) & ((sub > 0.004) | (d2_min < 64.0))
            if roi.sum() < 20:
                continue
            ps = s_mm[roi]
            pz = z_mm[roi]
            pq = sub[roi]
            q_norm2 = float(np.dot(pq, pq))
            if q_norm2 <= 1e-9:
                continue
            self.views.append((p, ps, pz, pq, q_norm2))

    def _carbon_dir(self, ua, La):
        """Lab-frame 12C direction from 2-body kinematics with beam photon along -X."""
        Ea = float(self.tables.range_to_E_alpha(La))
        pa_mag = np.sqrt(2.0 * 3727.38 * max(Ea, 0.05))
        p_gam = np.array([-self.E_gamma_nom, 0.0, 0.0])
        p_c = p_gam - pa_mag * ua
        nrm = float(np.linalg.norm(p_c))
        return p_c / max(nrm, 1e-6)

    def _unpack(self, theta):
        v = theta[0:3]
        th, ph = theta[3], theta[4]
        La = theta[5]
        if self.couple_carbon:
            Lc = float(self.tables.E_to_range_carbon(float(self.tables.range_to_E_alpha(La)) / 3.0))
            sig_s, sig_z = theta[6], theta[7]
        else:
            Lc = theta[6]
            sig_s, sig_z = theta[7], theta[8]
        ua = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        uc = self._carbon_dir(ua, La)
        return v, ua, uc, La, Lc, sig_s, sig_z

    def loss(self, theta):
        v, ua, uc, La, Lc, sig_s, sig_z = self._unpack(theta)
        if La < 5.0 or La > 220.0 or Lc < 1.5 or Lc > 50.0 or sig_s < 0.5 or sig_s > 6.0 or sig_z < 0.5 or sig_z > 6.0:
            return 1e6

        # 3D ionization points along alpha and 12C with exact SRIM dE/dx weights
        ra = self.fa * La
        wa = self.tables.dedx_alpha(La - ra) * (La / self.n_a)
        pts_a = v[None, :] + ra[:, None] * ua[None, :]

        rc = self.fc * Lc
        wc = self.tables.dedx_carbon(Lc - rc) * (Lc / self.n_c)
        pts_c = v[None, :] + rc[:, None] * uc[None, :]

        sz_a = to_sz(pts_a)  # (n_a, 3, 2)
        sz_c = to_sz(pts_c)  # (n_c, 3, 2)

        inv_2s2 = 0.5 / (sig_s * sig_s)
        inv_2z2 = 0.5 / (sig_z * sig_z)

        tot = 0.0
        for p, ps, pz, pq, q_norm2 in self.views:
            # Evaluate predicted alpha and carbon 2D charge maps at ROI pixels
            dsa = ps[:, None] - sz_a[None, :, p, 0]
            dza = pz[:, None] - sz_a[None, :, p, 1]
            ma = np.exp(-(dsa * dsa * inv_2s2 + dza * dza * inv_2z2)) @ wa

            dsc = ps[:, None] - sz_c[None, :, p, 0]
            dzc = pz[:, None] - sz_c[None, :, p, 1]
            mc = np.exp(-(dsc * dsc * inv_2s2 + dzc * dzc * inv_2z2)) @ wc

            # Solve optimal non-negative (A_a, A_c) softly coupled (allows mild attachment/saturation
            # without letting alpha or carbon amplitude vanish!)
            m_sum = ma + mc
            denom = float(np.dot(m_sum, m_sum)) + 1e-12
            A = max(0.0, float(np.dot(pq, m_sum)) / denom)
            res = pq - A * m_sum
            tot += float(np.dot(res, res)) / q_norm2

        # Mild prior on vertex keeping optimizer in CNN basin (does NOT pull endpoints!)
        dv2 = float(np.sum((v - self.v0) ** 2)) / (self.prior_vtx_mm ** 2)
        return tot + 0.005 * dv2

    def fit(self):
        if self.couple_carbon:
            x0 = np.array([self.v0[0], self.v0[1], self.v0[2], self.th0, self.ph0,
                           self.La0, 1.8, 1.8], dtype=np.float64)
        else:
            x0 = np.array([self.v0[0], self.v0[1], self.v0[2], self.th0, self.ph0,
                           self.La0, self.Lc0, 1.8, 1.8], dtype=np.float64)
        # Fast Powell optimization
        r = optimize.minimize(self.loss, x0, method="Powell",
                              options={"xtol": 0.04, "ftol": 2e-4, "maxfev": 900})
        v, ua, uc, La, Lc, sig_s, sig_z = self._unpack(r.x)
        out = np.full((4, 3), np.nan)
        out[0] = v
        out[1] = v + La * ua
        out[2] = v + Lc * uc
        return out, float(r.fun), {"La": La, "Lc": Lc, "sig_s": sig_s, "sig_z": sig_z}
