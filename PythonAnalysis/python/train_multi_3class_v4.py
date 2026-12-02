"""Unified Multi-Pressure (190 mbar + 250 mbar) 3-class TPC CNN v4:
Separates O16(g,p)N15 (class 0), O16(g,a)C12 (class 1), and C12(g,3a) (class 2)
while simultaneously reconstructing 3D vertex + track endpoints across BOTH pressures!

Key physics & geometry innovations:
  1. Zero-distortion canonical Z scaling: 250 mbar MC targets (dz/dt = 0.3240 mm/cell)
     have their Z coordinate scaled by (0.3048 / 0.3240) during training so the network's
     internal canonical scale c_ref = 0.3048 mm/cell maps time bins identically for BOTH
     190 mbar and 250 mbar; at inference, multiplying z_pred by (dz_run / 0.3048) restores
     exact physical Z for any gas pressure / sampling frequency!
  2. Pressure- and gain-matched SNR augmentation matching real HIγS 2022 calibrations:
     - 190 mbar (gain 206k): protons peak_adc in [300, 1200], O16/3a in [1600, 3800]
     - 250 mbar (gain 60k):  protons peak_adc in [160,  620], O16/3a in [ 750, 2000]
     Forcing the classifier to rely on true Bragg-peak dE/dx & track-length-ratio physics
     rather than absolute length or single-run ADC noise level.
"""
import argparse, glob, json, os, sys
import tensorflow as tf

sys.path.insert(0, "/home/jovyan/ELITPC/TPCReco/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/thesis/tools")
from io_multiprong import countEvents, openDataset
import train_multiprong_v3 as v3

Z_REF_190 = 0.3048  # 0.762 cm/us * 10 / 25.0 MHz
Z_250 = 0.3240      # 0.405 cm/us * 10 / 12.5 MHz


def augment_with_snr(img, peak_lo, peak_hi, strip_blur_prob=0.25):
    x = tf.maximum(img, 0.0)
    # 0. Mild strip-axis transverse PSF jitter (only mild when MC is physically calibrated!)
    if strip_blur_prob > 0.0 and tf.random.uniform(()) < strip_blur_prob:
        sig_s = tf.random.uniform((), 0.20, 0.55)
        ks = tf.range(-2, 3, dtype=tf.float32)
        k1 = tf.exp(-0.5 * (ks / sig_s) ** 2)
        k1 = k1 / tf.reduce_sum(k1)
        ker = tf.tile(tf.reshape(k1, (5, 1, 1, 1)), (1, 1, 3, 1))
        x = tf.nn.depthwise_conv2d(x[None], ker, strides=[1, 1, 1, 1], padding="SAME")[0]
    # 1. Per-projection + mild per-strip Micromegas gain jitter
    x = x * tf.random.uniform((1, 1, 3), 0.88, 1.12)
    if tf.random.uniform(()) < 0.50:
        sg = tf.clip_by_value(1.0 + tf.random.normal((256, 1, 3), stddev=0.07), 0.7, 1.3)
        x = x * sg
    # 2. Drift electron attachment (0..45%)
    if tf.random.uniform(()) < 0.80:
        alpha = tf.random.uniform((), 0.0, 0.45)
        t_norm = tf.linspace(0.0, 1.0, 512)[None, :, None]
        x = x * tf.exp(-alpha * t_norm)
    # 3. Gamma jitter
    if tf.random.uniform(()) < 0.50:
        gamma = tf.random.uniform((), 0.82, 1.18)
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        x = tf.pow(x / mx, gamma) * mx
    # 4. SNR-matched pedestal noise + mlHitFilter threshold envelope (+-2 strips, +-5 time cells)
    if tf.random.uniform(()) < 0.85:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        x = x / mx
        peak_adc = tf.random.uniform((), peak_lo, peak_hi)
        noise_adc = tf.random.uniform((), 10.0, 22.0)
        thr_adc = tf.random.uniform((), 25.0, 45.0)
        x_noisy = x + tf.random.normal(tf.shape(x), stddev=noise_adc / peak_adc)
        seed = tf.cast(x_noisy > (thr_adc / peak_adc), tf.float32)
        mask = tf.nn.max_pool2d(seed[None], ksize=(5, 11), strides=1, padding="SAME")[0]
        x = tf.maximum(x_noisy * mask, 0.0)
    # 5. Realistic 64-strip AGET chip crosstalk curtain (1 view OR all 3 views, matching v3_hcross_drift!)
    if tf.random.uniform(()) < 0.40:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        t_pk = tf.cast(tf.argmax(tf.reduce_max(x, axis=(0, 2))), tf.int32)
        tc = tf.clip_by_value(t_pk + tf.random.uniform((), -5, 6, dtype=tf.int32), 5, 506)
        hw = tf.random.uniform((), 3, 10, dtype=tf.int32)
        rows = tf.range(256)[:, None]
        cols = tf.range(512)[None, :]
        t_mask = tf.abs(cols - tc) <= hw
        if tf.random.uniform(()) < 0.55:
            stripes = []
            for ch_i in range(3):
                s_pk = tf.cast(tf.argmax(tf.reduce_max(x[:, :, ch_i], axis=1)), tf.int32)
                s0 = tf.clip_by_value(s_pk - tf.random.uniform((), 10, 50, dtype=tf.int32), 0, 192)
                st = tf.cast((rows >= s0) & (rows < s0 + 64) & t_mask, tf.float32)
                amp = tf.random.uniform((), 0.008, 0.045) * mx
                keep = tf.cast(tf.random.uniform((256, 512)) > 0.25, tf.float32)
                stripes.append(st * amp * keep)
            x = x + tf.stack(stripes, axis=-1)
        else:
            ch_idx = tf.random.uniform((), 0, 3, dtype=tf.int32)
            s0 = tf.random.uniform((), 0, 192, dtype=tf.int32)
            st = tf.cast((rows >= s0) & (rows < s0 + 64) & t_mask, tf.float32)
            amp = tf.random.uniform((), 0.008, 0.045) * mx
            x = x + st[:, :, None] * amp * tf.one_hot(ch_idx, 3)[None, None, :]
    # 6. Occasional 1-2 strip horizontal saturation recovery tail (golden calibration: 0.004..0.015)
    if tf.random.uniform(()) < 0.35:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        ch_idx = tf.random.uniform((), 0, 3, dtype=tf.int32)
        proj = x[:, :, ch_idx]
        s_pk = tf.cast(tf.argmax(tf.reduce_max(proj, axis=1)), tf.int32)
        t_pk = tf.cast(tf.argmax(proj[s_pk]), tf.int32)
        hw_s = tf.random.uniform((), 0, 2, dtype=tf.int32)
        rows = tf.range(256)[:, None]
        cols = tf.range(512)[None, :]
        tail = tf.cast((tf.abs(rows - s_pk) <= hw_s) & (cols >= t_pk), tf.float32)
        amp = tf.random.uniform((), 0.004, 0.015) * mx
        x = x + tail[:, :, None] * amp * tf.one_hot(ch_idx, 3)[None, None, :]
    mx = tf.maximum(tf.reduce_max(x), 1e-6)
    return x / mx


def expand_dirs(patterns):
    out = []
    for pat in patterns:
        m = sorted(glob.glob(pat))
        out.extend(m if m else [pat])
    return out


def make_group(dirs, cls_id, peak_lo, peak_hi, z_scale, val_fraction=0.1, seed=1):
    dirs = expand_dirs(dirs)
    trs, vas = [], []
    z_vec = tf.constant([1.0, 1.0, z_scale], dtype=tf.float32)[None, :]
    for d in dirs:
        ds = openDataset(d)
        k = max(1, int(countEvents(d) * val_fraction))
        vas.append(ds.take(k))
        trs.append(ds.skip(k).shuffle(max(16, 4000 // len(dirs)), seed=seed).repeat())
    tr_g = tf.data.Dataset.sample_from_datasets(trs, seed=seed)
    va_g = tf.data.Dataset.sample_from_datasets(vas, seed=seed, stop_on_empty_dataset=False)

    def map_tr(e):
        feat = augment_with_snr(tf.maximum(e["features"], 0.0), peak_lo, peak_hi)
        pts = (e["sim"] * z_vec) / v3.SCALE
        return feat, {"n_tracks": tf.constant(cls_id, tf.int32), "points": pts}

    def map_va(e):
        feat = tf.maximum(e["features"], 0.0)
        feat = feat / tf.maximum(tf.reduce_max(feat), 1e-6)
        pts = (e["sim"] * z_vec) / v3.SCALE
        return feat, {"n_tracks": tf.constant(cls_id, tf.int32), "points": pts}

    return tr_g.map(map_tr, tf.data.AUTOTUNE), va_g.map(map_va, tf.data.AUTOTUNE)


def load_multi_3class(p190, a190, t190, p250, a250, t250, val_fraction=0.1, batch=32, seed=1, val_events=2400):
    zs250 = Z_REF_190 / Z_250
    tr_p190, va_p190 = make_group(p190, 0, 300.0, 1200.0, 1.0, val_fraction, seed + 1)
    tr_a190, va_a190 = make_group(a190, 1, 900.0, 3800.0, 1.0, val_fraction, seed + 2)
    tr_t190, va_t190 = make_group(t190, 2, 900.0, 3800.0, 1.0, val_fraction, seed + 3)

    tr_p250, va_p250 = make_group(p250, 0, 160.0, 620.0, zs250, val_fraction, seed + 4)
    tr_a250, va_a250 = make_group(a250, 1, 750.0, 2400.0, zs250, val_fraction, seed + 5)
    tr_t250, va_t250 = make_group(t250, 2, 750.0, 2400.0, zs250, val_fraction, seed + 6)

    # Equal weight across all 6 (pressure x class) buckets!
    tr = tf.data.Dataset.sample_from_datasets(
        [tr_p190, tr_a190, tr_t190, tr_p250, tr_a250, tr_t250],
        weights=[1 / 6] * 6,
        seed=seed,
    )
    tr = tr.shuffle(1200, seed=seed).batch(batch).prefetch(tf.data.AUTOTUNE)

    va = tf.data.Dataset.sample_from_datasets(
        [va_p190, va_a190, va_t190, va_p250, va_a250, va_t250],
        seed=seed,
        stop_on_empty_dataset=False,
    )
    if val_events:
        va = va.take(val_events).cache()
    va = va.batch(batch).prefetch(tf.data.AUTOTUNE)
    return tr, va


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--p190", nargs="+", required=True)
    p.add_argument("--a190", nargs="+", required=True)
    p.add_argument("--t190", nargs="+", required=True)
    p.add_argument("--p250", nargs="+", required=True)
    p.add_argument("--a250", nargs="+", required=True)
    p.add_argument("--t250", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=float, default=1.25)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--huber-delta-mm", type=float, default=6.0)
    p.add_argument("--val-events", type=int, default=2400)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    v3.HUBER_DELTA = a.huber_delta_mm / v3.SCALE
    tf.keras.utils.set_random_seed(a.seed)
    tr, va = load_multi_3class(
        a.p190, a.a190, a.t190, a.p250, a.a250, a.t250,
        batch=a.batch, seed=a.seed, val_events=a.val_events,
    )
    model = v3.build_model_v3(width=a.width, head="heatmap_cross", z_mm_per_cell=Z_REF_190, n_classes=3)
    lr = tf.keras.optimizers.schedules.CosineDecay(a.lr, decay_steps=a.epochs * a.steps, alpha=0.01)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss={"n_tracks": v3.smooth_scce, "points": v3.points_loss},
        loss_weights={"n_tracks": 0.15, "points": 1.0},
        metrics={"n_tracks": tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")},
    )
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
    cb = [
        tf.keras.callbacks.ModelCheckpoint(f"{a.out}/model.keras", monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ModelCheckpoint(f"{a.out}/model_last.keras", save_best_only=False),
        tf.keras.callbacks.CSVLogger(f"{a.out}/history.csv", append=True),
    ]
    model.fit(tr, validation_data=va, epochs=a.epochs, steps_per_epoch=a.steps, callbacks=cb)


if __name__ == "__main__":
    main()
