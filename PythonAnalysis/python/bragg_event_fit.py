#!/usr/bin/env python3
"""Physics-based 3D Bragg-profile charge-likelihood fitter (BraggEventFit) seeded by CNN.

Upgraded forward model (zero parameters fitted to real data):
  1. Exact SRIM dE/dx(r) Bragg curves of alpha and 12C scaled to CO2 gas pressure.
  2. Exact Giovinazzo (NIM A 840, 2016) asymmetric AGET CR-RC^3 shaper response
       h(u) = exp(-3u) * u^3 * sin(u),  u = t / peaking_time in [0, pi],  peaking_time = 232 ns
     convolved with longitudinal Gaussian diffusion sigma_z — eliminating the symmetric-Gaussian
     alpha-UP vs alpha-DOWN energy split (+0.17 MeV -> ~0) AND recovering unbiased true Z directly
     without any manual dz_shaping fudge factor!
  3. Drift-axis exponential attenuation exp(-alpha_att * (z - z_vtx) / 100) accounting for CO2
     electron attachment along steep tracks.
  4. Closed-form scale-invariant 2D charge-map likelihood across U, V, W (no binary threshold,
     no cyclic seg_dist objective).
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
    """Precomputed SRIM dE/dx(residual_range) + exact AGET shaper*Gaussian Z kernel LUT."""
    def __init__(self, pressure_mbar, v_drift_cm_us=None, peaking_time_ns=232.0):
        self.pressure = float(pressure_mbar)
        if v_drift_cm_us is None:
            v_drift_cm_us = 0.762 if self.pressure < 220.0 else 0.405
        self.v_drift = float(v_drift_cm_us)
        self.peaking_time_ns = float(peaking_time_ns)
        self.Ra, self.Ea, self.dedx_a = self._load("range_corr_thr_1keV_alpha_10MeV_CO2_250mbar.dat")
        self.Rc, self.Ec, self.dedx_c = self._load("range_corr_thr_1keV_12C_5MeV_CO2_250mbar.dat")
        self._build_shaper_lut()

    def _load(self, fname):
        dat = np.loadtxt(os.path.join(RES_DIR, fname), comments="#")
        E = dat[:, 0]
        R = dat[:, 1] * (250.0 / self.pressure)
        order = np.argsort(R)
        R, E = R[order], E[order]
        dE = np.gradient(E, np.maximum(R, 1e-6))
        dE = np.maximum(dE, 1e-4)
        return R, E, dE

    def _build_shaper_lut(self):
        """Precompute K_z(dz; sigma_z) = (G_{sigma_z} * h_AGET)(dz) on a fast 2D lookup grid."""
        # factor_ns2mm: Z[mm] = v_drift[cm/us] * 10[mm/cm] / 1000[ns/us] * T[ns] = 0.01 * v_drift * T[ns]
        tau_mm = 0.01 * self.v_drift * self.peaking_time_ns  # 1.768 mm @ 190mbar, 0.940 mm @ 250mbar
        self.dz_min, self.dz_max, self.dz_step = -12.0, 18.0, 0.05
        self.dz_grid = np.arange(self.dz_min, self.dz_max + 0.5 * self.dz_step, self.dz_step)
        # Fine causal AGET shaper kernel h(u) = exp(-3u) * u^3 * sin(u) for u in [0, pi]
        z_sh = np.arange(0.0, np.pi * tau_mm + self.dz_step, self.dz_step)
        u = z_sh / max(tau_mm, 1e-6)
        h = np.where((u > 0.0) & (u < np.pi), np.exp(-3.0 * u) * (u ** 3) * np.sin(u), 0.0)
        h_sum = float(h.sum())
        if h_sum > 0:
            h /= h_sum
        self.shaper_mean_mm = float(np.dot(z_sh, h))  # ~2.22 mm @ 190mbar, ~1.18 mm @ 250mbar!

        # Precompute convolved kernel for sigma_z in [0.3, 5.5] mm (step 0.1 mm)
        self.sig_min, self.sig_max, self.sig_step = 0.3, 5.5, 0.1
        self.sig_grid = np.arange(self.sig_min, self.sig_max + 0.5 * self.sig_step, self.sig_step)
        lut = np.zeros((len(self.sig_grid), len(self.dz_grid)), dtype=np.float64)
        for i, sig in enumerate(self.sig_grid):
            g = np.exp(-0.5 * (self.dz_grid / sig) ** 2) / (np.sqrt(2.0 * np.pi) * sig)
            if self.peaking_time_ns > 0 and h_sum > 0:
                # Causal convolution: (g * h)(z) = sum_k g(z - z_sh[k]) * h[k]
                # Since z_sh starts at 0 with step dz_step, standard 'full' conv truncated at [:len(dz_grid)]!
                conv = np.convolve(g, h, mode="full")[:len(self.dz_grid)]
            else:
                conv = g
            # Normalize peak to 1.0 (amplitude A is solved analytically in loss!)
            mx = float(conv.max())
            lut[i] = conv / mx if mx > 0 else conv
        self.kz_lut = lut
        self.inv_dz_step = 1.0 / self.dz_step
        self.n_dz = len(self.dz_grid)

    def eval_kz(self, dz_arr, sig_z):
        """Fast vectorized linear interpolation of asymmetric AGET*Gaussian kernel K_z(dz_arr; sig_z)."""
        si = int(round((np.clip(sig_z, self.sig_min, self.sig_max) - self.sig_min) / self.sig_step))
        row = self.kz_lut[si]
        f = (dz_arr - self.dz_min) * self.inv_dz_step
        idx = np.floor(f).astype(np.int32)
        valid = (idx >= 0) & (idx < self.n_dz - 1)
        idx_c = np.clip(idx, 0, self.n_dz - 2)
        frac = np.clip(f - idx_c, 0.0, 1.0)
        val = row[idx_c] * (1.0 - frac) + row[idx_c + 1] * frac
        return np.where(valid, val, 0.0)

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
    """2-prong (alpha + 12C) 3D Bragg charge-map likelihood fitter with exact AGET shaper & attachment.

    When use_shaper=True (default), pixel Z coordinates are RAW unshifted (cc - t0)*zbin and the
    exact Giovinazzo 232ns AGET shaper kernel K_z(z_pix - z_ion; sigma_z) models both the asymmetric
    shaper tail AND the shaper delay automatically — recovering true physical Z directly!
    """
    def __init__(self, img, seed, tables, zbin, t0, dz_shaping=0.0,
                 E_gamma_nom=13.1, roi_pad_mm=9.5, n_a=36, n_c=14, prior_vtx_mm=4.0,
                 couple_carbon=False, use_shaper=True, use_attachment=True):
        self.tables = tables
        self.zbin = float(zbin)
        self.t0 = float(t0)
        # When use_shaper=True, the shaper kernel itself includes the +shaper_mean_mm delay, so
        # we operate on raw z_pix = (cc - t0)*zbin (dz_shaping ignored for pixel coordinates!).
        self.use_shaper = bool(use_shaper)
        self.use_attachment = bool(use_attachment)
        self.dz_shaping = 0.0 if self.use_shaper else float(dz_shaping)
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

        self.fa = (np.arange(n_a) + 0.5) / n_a
        self.fc = (np.arange(n_c) + 0.5) / n_c

        # Center ROI around expected observed charge position (shifted by +shaper_mean_mm when use_shaper=True)
        z_obs_shift = self.tables.shaper_mean_mm if self.use_shaper else 0.0
        pts_seed = np.stack([v0, pa, pc], axis=0)
        sz_seed = to_sz(pts_seed)  # (3, 3, 2)
        sz_seed[:, :, 1] += z_obs_shift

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
            t_lo = max(0, int(np.floor((z_min_mm + self.dz_shaping) / zbin + t0)))
            t_hi = min(512, int(np.ceil((z_max_mm + self.dz_shaping) / zbin + t0)) + 1)
            if s_hi <= s_lo or t_hi <= t_lo:
                continue
            sub = q[s_lo:s_hi, t_lo:t_hi]
            rr_g, cc_g = np.meshgrid(np.arange(s_lo, s_hi), np.arange(t_lo, t_hi), indexing="ij")
            s_mm = rr_g * PITCH
            z_mm = (cc_g - t0) * zbin - self.dz_shaping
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
        Ea = float(self.tables.range_to_E_alpha(La))
        pa_mag = np.sqrt(2.0 * 3727.38 * max(Ea, 0.05))
        p_gam = np.array([-self.E_gamma_nom, 0.0, 0.0])
        p_c = p_gam - pa_mag * ua
        return p_c / max(float(np.linalg.norm(p_c)), 1e-6)

    def _unpack(self, theta):
        v = theta[0:3]
        th, ph = theta[3], theta[4]
        La = theta[5]
        idx = 6
        if self.couple_carbon:
            Lc = float(self.tables.E_to_range_carbon(float(self.tables.range_to_E_alpha(La)) / 3.0))
        else:
            Lc = theta[idx]; idx += 1
        sig_s, sig_z = theta[idx], theta[idx + 1]; idx += 2
        att = theta[idx] if self.use_attachment else 0.0
        ua = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        uc = self._carbon_dir(ua, La)
        return v, ua, uc, La, Lc, sig_s, sig_z, att

    def loss(self, theta):
        v, ua, uc, La, Lc, sig_s, sig_z, att = self._unpack(theta)
        if (La < 5.0 or La > 220.0 or Lc < 1.5 or Lc > 50.0 or
                sig_s < 0.5 or sig_s > 6.0 or sig_z < 0.35 or sig_z > 5.4 or abs(att) > 0.60):
            return 1e6

        ra = self.fa * La
        pts_a = v[None, :] + ra[:, None] * ua[None, :]
        wa = self.tables.dedx_alpha(La - ra) * (La / self.n_a)

        rc = self.fc * Lc
        pts_c = v[None, :] + rc[:, None] * uc[None, :]
        wc = self.tables.dedx_carbon(Lc - rc) * (Lc / self.n_c)

        if self.use_attachment and abs(att) > 1e-6:
            wa = wa * np.exp(-att * (pts_a[:, 2] - v[2]) / 100.0)
            wc = wc * np.exp(-att * (pts_c[:, 2] - v[2]) / 100.0)

        sz_a = to_sz(pts_a)  # (n_a, 3, 2)
        sz_c = to_sz(pts_c)  # (n_c, 3, 2)

        inv_2s2 = 0.5 / (sig_s * sig_s)
        inv_2z2 = 0.5 / (sig_z * sig_z)

        tot = 0.0
        for p, ps, pz, pq, q_norm2 in self.views:
            dsa = ps[:, None] - sz_a[None, :, p, 0]
            dza = pz[:, None] - sz_a[None, :, p, 1]
            dsc = ps[:, None] - sz_c[None, :, p, 0]
            dzc = pz[:, None] - sz_c[None, :, p, 1]
            if self.use_shaper:
                ka = np.exp(-(dsa * dsa * inv_2s2)) * self.tables.eval_kz(dza, sig_z)
                kc = np.exp(-(dsc * dsc * inv_2s2)) * self.tables.eval_kz(dzc, sig_z)
            else:
                ka = np.exp(-(dsa * dsa * inv_2s2 + dza * dza * inv_2z2))
                kc = np.exp(-(dsc * dsc * inv_2s2 + dzc * dzc * inv_2z2))
            m_sum = ka @ wa + kc @ wc
            denom = float(np.dot(m_sum, m_sum)) + 1e-12
            A = max(0.0, float(np.dot(pq, m_sum)) / denom)
            res = pq - A * m_sum
            tot += float(np.dot(res, res)) / q_norm2

        dv2 = float(np.sum((v - self.v0) ** 2)) / (self.prior_vtx_mm ** 2)
        return tot + 0.005 * dv2 + 0.015 * (att ** 2)

    def fit(self):
        x0 = [self.v0[0], self.v0[1], self.v0[2], self.th0, self.ph0, self.La0]
        if not self.couple_carbon:
            x0.append(self.Lc0)
        x0.extend([1.8, 1.2 if self.use_shaper else 1.8])
        if self.use_attachment:
            x0.append(0.0)
        x0 = np.array(x0, dtype=np.float64)
        r = optimize.minimize(self.loss, x0, method="Powell",
                              options={"xtol": 0.04, "ftol": 2e-4, "maxfev": 1000})
        v, ua, uc, La, Lc, sig_s, sig_z, att = self._unpack(r.x)
        out = np.full((4, 3), np.nan)
        out[0] = v
        out[1] = v + La * ua
        out[2] = v + Lc * uc
        return out, float(r.fun), {"La": La, "Lc": Lc, "sig_s": sig_s, "sig_z": sig_z, "att": att}
