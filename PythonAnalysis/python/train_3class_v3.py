"""3-class reaction-aware TPC CNN v3: separates O16(g,p)N15 (class 0), O16(g,a)C12 (class 1), and C12(g,3a) (class 2)
while simultaneously reconstructing 3D vertex + track endpoints for ALL three channels!

Uses exact SNR-matched detector augmentation:
  - Protons (class 0): peak_adc in [350, 900] (matching real HIγS 190 mbar med q_max = 556 ADC -> ~6% threshold / ~3% noise!)
  - Alpha+C12 & 3-alpha (classes 1, 2): peak_adc in [1000, 3800] (matching med q_max = 2562 ADC).
"""
import argparse, glob, json, os, sys
import tensorflow as tf

sys.path.insert(0, "/home/jovyan/ELITPC/TPCReco/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/thesis/tools")
from io_multiprong import countEvents, openDataset
import train_multiprong_v3 as v3


def augment_with_snr(img, peak_lo, peak_hi):
    x = tf.maximum(img, 0.0)
    # 1. Per-projection gain jitter
    x = x * tf.random.uniform((1, 1, 3), 0.88, 1.12)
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
    # 5. Occasional 64-strip AGET crosstalk (mainly on high-charge events, rare on low-charge protons)
    if tf.random.uniform(()) < 0.30:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        t_pk = tf.cast(tf.argmax(tf.reduce_max(x, axis=(0, 2))), tf.int32)
        tc = tf.clip_by_value(t_pk + tf.random.uniform((), -5, 6, dtype=tf.int32), 5, 506)
        hw = tf.random.uniform((), 3, 10, dtype=tf.int32)
        rows = tf.range(256)[:, None]
        cols = tf.range(512)[None, :]
        t_mask = tf.abs(cols - tc) <= hw
        ch_idx = tf.random.uniform((), 0, 3, dtype=tf.int32)
        s0 = tf.random.uniform((), 0, 192, dtype=tf.int32)
        st = tf.cast((rows >= s0) & (rows < s0 + 64) & t_mask, tf.float32)
        amp = tf.random.uniform((), 0.008, 0.045) * mx
        x = x + st[:, :, None] * amp * tf.one_hot(ch_idx, 3)[None, None, :]
    # 6. Occasional 1-strip horizontal saturation recovery tail (real data: 0.006..0.009 of peak!)
    if tf.random.uniform(()) < 0.25:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        ch_idx = tf.random.uniform((), 0, 3, dtype=tf.int32)
        proj = x[:, :, ch_idx]
        s_pk = tf.cast(tf.argmax(tf.reduce_max(proj, axis=1)), tf.int32)
        t_pk = tf.cast(tf.argmax(proj[s_pk]), tf.int32)
        rows = tf.range(256)[:, None]
        cols = tf.range(512)[None, :]
        tail = tf.cast((rows == s_pk) & (cols >= t_pk), tf.float32)
        amp = tf.random.uniform((), 0.004, 0.014) * mx
        x = x + tail[:, :, None] * amp * tf.one_hot(ch_idx, 3)[None, None, :]
    mx = tf.maximum(tf.reduce_max(x), 1e-6)
    return x / mx


def _expand(pats):
    out = []
    for p in pats:
        m = sorted(glob.glob(p))
        out.extend(m if m else [p])
    return out


def load_3class(proton_dirs, alpha_dirs, three_dirs, val_fraction=0.1, batch=32, seed=1, val_events=1500,
                p_snr=(300.0, 950.0), a_snr=(1000.0, 3800.0)):
    # Balance classes equally: 1/3 proton, 1/3 alpha+C12, 1/3 3-alpha
    def make_group(dirs, cls_id, peak_lo, peak_hi):
        dirs = _expand(dirs)
        trs, vas = [], []
        for d in dirs:
            ds = openDataset(d)
            k = int(countEvents(d) * val_fraction)
            vas.append(ds.take(k))
            trs.append(ds.skip(k).shuffle(max(16, 4000 // len(dirs)), seed=seed).repeat())
        tr_g = tf.data.Dataset.sample_from_datasets(trs, seed=seed)
        va_g = tf.data.Dataset.sample_from_datasets(vas, seed=seed, stop_on_empty_dataset=False)

        def map_tr(e):
            feat = augment_with_snr(tf.maximum(e["features"], 0.0), peak_lo, peak_hi)
            return feat, {"n_tracks": tf.constant(cls_id, tf.int32), "points": e["sim"] / v3.SCALE}

        def map_va(e):
            feat = tf.maximum(e["features"], 0.0)
            feat = feat / tf.maximum(tf.reduce_max(feat), 1e-6)
            return feat, {"n_tracks": tf.constant(cls_id, tf.int32), "points": e["sim"] / v3.SCALE}

        return tr_g.map(map_tr, tf.data.AUTOTUNE), va_g.map(map_va, tf.data.AUTOTUNE)

    tr0, va0 = make_group(proton_dirs, 0, p_snr[0], p_snr[1])
    tr1, va1 = make_group(alpha_dirs, 1, a_snr[0], a_snr[1])
    tr2, va2 = make_group(three_dirs, 2, a_snr[0], a_snr[1])

    tr = tf.data.Dataset.sample_from_datasets([tr0, tr1, tr2], weights=[0.34, 0.33, 0.33], seed=seed)
    tr = tr.shuffle(1000, seed=seed).batch(batch).prefetch(tf.data.AUTOTUNE)
    va = tf.data.Dataset.sample_from_datasets([va0, va1, va2], seed=seed, stop_on_empty_dataset=False)
    if val_events:
        va = va.take(val_events).cache()
    va = va.batch(batch).prefetch(tf.data.AUTOTUNE)
    return tr, va


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proton", nargs="+", required=True)
    p.add_argument("--alpha", nargs="+", required=True)
    p.add_argument("--three", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--huber-delta-mm", type=float, default=10.0)
    p.add_argument("--z-mm-per-cell", type=float, default=0.3048)
    p.add_argument("--p-snr", type=float, nargs=2, default=[300.0, 950.0])
    p.add_argument("--a-snr", type=float, nargs=2, default=[1000.0, 3800.0])
    p.add_argument("--val-events", type=int, default=1500)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    v3.HUBER_DELTA = a.huber_delta_mm / v3.SCALE
    tf.keras.utils.set_random_seed(a.seed)
    tr, va = load_3class(a.proton, a.alpha, a.three, batch=a.batch, seed=a.seed, val_events=a.val_events,
                         p_snr=tuple(a.p_snr), a_snr=tuple(a.a_snr))
    model = v3.build_model_v3(width=1.0, head="heatmap_cross", z_mm_per_cell=a.z_mm_per_cell, n_classes=3)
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
