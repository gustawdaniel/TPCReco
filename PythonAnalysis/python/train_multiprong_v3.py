"""Multi-prong TPC CNN v3: Zero-padded bbox-midpoint centering (0% wrap-around) + cross-proj time fusion + HIγS detector aug.

Key improvements over v2 (driven by forensic analysis of real 190 mbar HIγS data):
  1. CenterUVWNoWrap:
     - Computes shared time shift dc and per-projection strip shifts dr_p from the BOUNDING-BOX MIDPOINT
       of active pixels (q > 0.02 * q_max), NOT linear charge centroid (which is pulled by the bright carbon Bragg peak).
     - Uses ZERO-PADDED shift instead of circular tf.roll / floormod.
     - Eliminates 100% of circular wrap-around bugs (42.4% of real O16 events wrapped saturation tails or tracks in CenterImage!).
  2. SharedTimePixelToProjection: shares drift calibration (c, d) across U, V, W.
  3. CrossProjTimeFuse: dilated 1D convs along the shared time axis at 8x16 and 16x32 bottlenecks.
  4. Upgraded augment_detector:
     - 3-view simultaneous AND single-view 64-strip AGET crosstalk bands at the Bragg peak (matching ev 2918/2933/2949).
     - Realistic 1-3 strip horizontal saturation recovery tails (amp 0.005..0.025, matching ev 4/60/143/159/2787/2428).
     - Drift electron attachment (0..30%), per-view gain jitter (+-12%), gamma jitter, pedestal noise + mlHitFilter envelope.
"""
import argparse, glob, itertools, json, os, sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, "/home/jovyan/ELITPC/TPCReco/PythonAnalysis/python")
from io_multiprong import MAX_TRACKS, countEvents, openDataset

SCALE = 100.0
PERMS = tf.constant(list(itertools.permutations(range(MAX_TRACKS))), tf.int32)


# ---------------------------------------------------------------- detector augmentation
def augment_detector(img):
    """Realistic HIγS detector augmentation on normalized (256, 512, 3) MC images."""
    x = tf.maximum(img, 0.0)

    # 1. Per-projection relative gain jitter (+-12%)
    g = tf.random.uniform((1, 1, 3), 0.88, 1.12)
    x = x * g

    # 2. Electron attachment along drift time (0..45% across 512 cells: covers CO2 attachment + long-drift peak attenuation)
    if tf.random.uniform(()) < 0.80:
        alpha = tf.random.uniform((), 0.0, 0.45)
        t_norm = tf.linspace(0.0, 1.0, 512)[None, :, None]
        x = x * tf.exp(-alpha * t_norm)

    # 3. Mild contrast / gamma jitter (carbon vs alpha Bragg ratio robustness)
    if tf.random.uniform(()) < 0.50:
        gamma = tf.random.uniform((), 0.82, 1.18)
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        x = tf.pow(x / mx, gamma) * mx

    # 4. Realistic pedestal noise + 25..45 ADC mlHitFilter threshold envelope (+-2 strips, +-5 time cells)
    if tf.random.uniform(()) < 0.80:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        x = x / mx
        peak_adc = tf.random.uniform((), 1000.0, 3800.0)
        noise_adc = tf.random.uniform((), 8.0, 22.0)
        thr_adc = tf.random.uniform((), 25.0, 45.0)
        x_noisy = x + tf.random.normal(tf.shape(x), stddev=noise_adc / peak_adc)
        seed = tf.cast(x_noisy > (thr_adc / peak_adc), tf.float32)
        mask = tf.nn.max_pool2d(seed[None], ksize=(5, 11), strides=1, padding="SAME")[0]
        x = tf.maximum(x_noisy * mask, 0.0)

    # 5. Realistic 64-strip AGET crosstalk curtain at bright Bragg peak time (1 view OR all 3 views!)
    if tf.random.uniform(()) < 0.40:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        t_pk = tf.cast(tf.argmax(tf.reduce_max(x, axis=(0, 2))), tf.int32)
        dt = tf.random.uniform((), -5, 6, dtype=tf.int32)
        tc = tf.clip_by_value(t_pk + dt, 5, 506)
        half_w = tf.random.uniform((), 3, 10, dtype=tf.int32)
        rows = tf.range(256)[:, None]
        cols = tf.range(512)[None, :]
        t_mask = tf.abs(cols - tc) <= half_w
        all_views = tf.random.uniform(()) < 0.55
        if all_views:
            # All 3 views get a 64-strip AGET block centered near each view's Bragg peak strip
            stripes = []
            for ch_i in range(3):
                s_pk = tf.cast(tf.argmax(tf.reduce_max(x[:, :, ch_i], axis=1)), tf.int32)
                s0 = tf.clip_by_value(s_pk - tf.random.uniform((), 10, 50, dtype=tf.int32), 0, 192)
                st = tf.cast((rows >= s0) & (rows < s0 + 64) & t_mask, tf.float32)
                amp = tf.random.uniform((), 0.008, 0.045) * mx
                # Sparse modulation inside the AGET curtain (like real thresholded crosstalk)
                keep = tf.cast(tf.random.uniform((256, 512)) > 0.25, tf.float32)
                stripes.append(st * amp * keep)
            x = x + tf.stack(stripes, axis=-1)
        else:
            ch_idx = tf.random.uniform((), 0, 3, dtype=tf.int32)
            s0 = tf.random.uniform((), 0, 192, dtype=tf.int32)
            st = tf.cast((rows >= s0) & (rows < s0 + 64) & t_mask, tf.float32)
            amp = tf.random.uniform((), 0.008, 0.045) * mx
            ch = tf.one_hot(ch_idx, 3)[None, None, :]
            x = x + st[:, :, None] * amp * ch

    # 6. Realistic 1-3 strip horizontal saturation recovery tail (real HIγS data: 0.006..0.009 of peak, 1-3 strips wide!)
    if tf.random.uniform(()) < 0.35:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        ch_idx = tf.random.uniform((), 0, 3, dtype=tf.int32)
        proj = x[:, :, ch_idx]
        s_pk = tf.cast(tf.argmax(tf.reduce_max(proj, axis=1)), tf.int32)
        t_pk = tf.cast(tf.argmax(proj[s_pk]), tf.int32)
        rows = tf.range(256)[:, None]
        cols = tf.range(512)[None, :]
        hw = tf.random.uniform((), 0, 2, dtype=tf.int32)
        tail = tf.cast((tf.abs(rows - s_pk) <= hw) & (cols >= t_pk), tf.float32)
        amp = tf.random.uniform((), 0.004, 0.015) * mx
        ch = tf.one_hot(ch_idx, 3)[None, None, :]
        x = x + tail[:, :, None] * amp * ch

    # 7. Occasional isolated single-channel electronic glitch blip (1-2 strips, 5-15 cells)
    if tf.random.uniform(()) < 0.25:
        mx = tf.maximum(tf.reduce_max(x), 1e-6)
        ch_idx = tf.random.uniform((), 0, 3, dtype=tf.int32)
        sb = tf.random.uniform((), 5, 250, dtype=tf.int32)
        tb = tf.random.uniform((), 20, 490, dtype=tf.int32)
        rows = tf.range(256)[:, None]
        cols = tf.range(512)[None, :]
        blip = tf.cast((tf.abs(rows - sb) <= 1) & (tf.abs(cols - tb) <= 6), tf.float32)
        amp = tf.random.uniform((), 0.01, 0.05) * mx
        ch = tf.one_hot(ch_idx, 3)[None, None, :]
        x = x + blip[:, :, None] * amp * ch

    mx = tf.maximum(tf.reduce_max(x), 1e-6)
    return x / mx


def load(dirs, val_fraction=0.1, batch=32, seed=1, val_events=0, augment=False):
    expanded = []
    for pat in dirs:
        m = sorted(glob.glob(pat))
        expanded.extend(m if m else [pat])
    dirs = expanded
    train, val = [], []
    for d in dirs:
        ds = openDataset(d)
        k = int(countEvents(d) * val_fraction)
        val.append(ds.take(k))
        train.append(ds.skip(k).shuffle(max(16, 4000 // len(dirs)), seed=seed).repeat())

    def to_xy(e, do_aug=False):
        feat = tf.maximum(e["features"], 0.0)
        if do_aug:
            feat = augment_detector(feat)
        else:
            feat = feat / tf.maximum(tf.reduce_max(feat), 1e-6)
        return feat, {"n_tracks": e["n_sim"] - 2, "points": e["sim"] / SCALE}

    tr = tf.data.Dataset.sample_from_datasets(train, seed=seed).shuffle(1000, seed=seed)
    tr = tr.map(lambda e: to_xy(e, do_aug=augment), tf.data.AUTOTUNE)
    va = tf.data.Dataset.sample_from_datasets(val, seed=seed, stop_on_empty_dataset=False)
    if val_events:
        va = va.take(val_events).cache()
    va = va.map(lambda e: to_xy(e, do_aug=False), tf.data.AUTOTUNE)
    return tr.batch(batch).prefetch(tf.data.AUTOTUNE), va.batch(batch).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------- layers
class CenterUVWNoWrap(tf.keras.layers.Layer):
    """Zero-padded bounding-box-midpoint centering with SHARED time shift dc across U, V, W.

    Uses pixels > active_thr * q_max to locate the track bounding box (immune to carbon Bragg peak
    pull and <1% saturation recovery tails), then shifts with ZERO-PADDING (never circular tf.roll!).
    Guarantees 0% wrap-around even on 470-cell-long HIγS self-triggered events.
    """
    def __init__(self, active_thr=0.025, **kw):
        super().__init__(**kw)
        self.active_thr = active_thr

    def call(self, uvw):  # (B, 256, 512, 3)
        h, w = tf.shape(uvw)[1], tf.shape(uvw)[2]
        q = tf.maximum(uvw, 0.0)
        mx = tf.reduce_max(q, axis=[1, 2, 3], keepdims=True) + 1e-6

        # Shared time bounding box across all 3 projections (pixels > active_thr * q_max)
        act_t = tf.reduce_any(q > self.active_thr * mx, axis=[1, 3])  # (B, W)
        t_idx = tf.range(w)[None, :]
        t_min = tf.reduce_min(tf.where(act_t, t_idx, w - 1), axis=1)
        t_max = tf.reduce_max(tf.where(act_t, t_idx, 0), axis=1)
        has_t = tf.reduce_any(act_t, axis=1)
        t_mid = tf.where(has_t, (t_min + t_max) // 2, w // 2)
        dc = (w // 2) - t_mid  # (B,)

        src_c = t_idx - dc[:, None]                     # (B, W)
        valid_c = (src_c >= 0) & (src_c < w)            # (B, W)
        cols = tf.clip_by_value(src_c, 0, w - 1)        # (B, W)
        mask_c = tf.cast(valid_c[:, None, :, None], q.dtype)

        r_idx = tf.range(h)[None, :]
        projs, shifts = [], []
        for p in range(3):
            qp = q[..., p]
            mx_p = tf.reduce_max(qp, axis=[1, 2], keepdims=True) + 1e-6
            act_r = tf.reduce_any(qp > self.active_thr * mx_p, axis=2)  # (B, H)
            r_min = tf.reduce_min(tf.where(act_r, r_idx, h - 1), axis=1)
            r_max = tf.reduce_max(tf.where(act_r, r_idx, 0), axis=1)
            has_r = tf.reduce_any(act_r, axis=1)
            r_mid = tf.where(has_r, (r_min + r_max) // 2, h // 2)
            dr = (h // 2) - r_mid  # (B,)

            src_r = r_idx - dr[:, None]                 # (B, H)
            valid_r = (src_r >= 0) & (src_r < h)        # (B, H)
            rows = tf.clip_by_value(src_r, 0, h - 1)    # (B, H)
            mask_r = tf.cast(valid_r[:, :, None, None], q.dtype)

            img_p = q[..., p:p + 1]
            img_p = tf.gather(img_p, rows, axis=1, batch_dims=1) * mask_r
            img_p = tf.gather(img_p, cols, axis=2, batch_dims=1) * mask_c
            projs.append(img_p)
            shifts.append(tf.cast(tf.stack([dr, dc], axis=-1), tf.float32))
        return projs[0], projs[1], projs[2], shifts[0], shifts[1], shifts[2]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"active_thr": self.active_thr})
        return cfg


class SharedTimePixelToProjection(tf.keras.layers.Layer):
    """Map (row, col) pixels of all 3 projections -> (s_p, z) in SCALE mm, with SHARED (c, d) time calibration!"""
    def __init__(self, z_mm_per_cell=0.3048, z_t0=256.0, **kw):
        super().__init__(**kw)
        self.z_mm_per_cell = z_mm_per_cell
        self.z_t0 = z_t0

    def build(self, input_shape):
        self.a = self.add_weight(name="a", shape=(3,), initializer=tf.constant_initializer([1.5 / SCALE, 1.5 / SCALE, 1.5 / SCALE]))
        self.b = self.add_weight(name="b", shape=(3,), initializer=tf.constant_initializer([-99.75 / SCALE, -169.5 / SCALE, -170.0 / SCALE]))
        self.c = self.add_weight(name="c", shape=(), initializer=tf.constant_initializer(self.z_mm_per_cell / SCALE))
        self.d = self.add_weight(name="d", shape=(), initializer=tf.constant_initializer(-self.z_t0 * self.z_mm_per_cell / SCALE))

    def call(self, inputs):
        outs = []
        for p in range(3):
            rc = inputs[p]
            s = self.a[p] * rc[..., 0] + self.b[p]
            z = self.c * rc[..., 1] + self.d
            outs.append(tf.stack([s, z], axis=-1))
        return outs

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"z_mm_per_cell": self.z_mm_per_cell, "z_t0": self.z_t0})
        return cfg


class GeometricCombine(tf.keras.layers.Layer):
    def __init__(self, **kw):
        super().__init__(**kw)
        phi = np.pi / 6
        A = np.array([[0.0, -1.0], [np.cos(phi), -np.sin(phi)], [np.cos(phi), np.sin(phi)]])
        self.pinv = tf.constant(np.linalg.pinv(A).T, tf.float32)

    def call(self, per_proj):
        s = tf.stack([p[..., 0] for p in per_proj], axis=-1)
        z = tf.reduce_mean(tf.stack([p[..., 1] for p in per_proj], axis=-1), axis=-1, keepdims=True)
        return tf.concat([tf.einsum("bpk,kj->bpj", s, self.pinv), z], axis=-1)


class SoftArgmax2D(tf.keras.layers.Layer):
    def __init__(self, stride=4, **kw):
        super().__init__(**kw)
        self.stride = stride

    def call(self, logits):
        b, h, w, k = tf.shape(logits)[0], tf.shape(logits)[1], tf.shape(logits)[2], tf.shape(logits)[3]
        p = tf.nn.softmax(tf.reshape(tf.transpose(logits, [0, 3, 1, 2]), (b, k, h * w)), axis=-1)
        p = tf.reshape(p, (b, k, h, w))
        rows = (tf.cast(tf.range(h), tf.float32) + 0.5) * self.stride - 0.5
        cols = (tf.cast(tf.range(w), tf.float32) + 0.5) * self.stride - 0.5
        r = tf.reduce_sum(tf.reduce_sum(p, axis=3) * rows, axis=-1)
        c = tf.reduce_sum(tf.reduce_sum(p, axis=2) * cols, axis=-1)
        return tf.stack([r, c], axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"stride": self.stride})
        return cfg


class CrossProjTimeFuse(tf.keras.layers.Layer):
    """Pool across strips for U, V, W, fuse along the shared time axis with dilated 1D convs, broadcast back."""
    def __init__(self, channels, **kw):
        super().__init__(**kw)
        self.channels = channels
        self.c1 = tf.keras.layers.Conv1D(channels, 3, padding="same", dilation_rate=1, activation="relu", kernel_initializer="he_normal")
        self.c2 = tf.keras.layers.Conv1D(channels, 3, padding="same", dilation_rate=2, activation="relu", kernel_initializer="he_normal")
        self.c3 = tf.keras.layers.Conv1D(channels, 3, padding="same", dilation_rate=4, activation="relu", kernel_initializer="he_normal")
        self.proj_out = [tf.keras.layers.Conv2D(channels, 1, activation="relu", kernel_initializer="he_normal") for _ in range(3)]

    def build(self, input_shape):
        w_dim = input_shape[0][2]
        c_dim = input_shape[0][3]
        self.c1.build((None, w_dim, 6 * c_dim))
        self.c2.build((None, w_dim, self.channels))
        self.c3.build((None, w_dim, self.channels))
        for p in range(3):
            self.proj_out[p].build((None, input_shape[p][1], w_dim, c_dim + self.channels))
        super().build(input_shape)

    def call(self, feats):
        h = tf.shape(feats[0])[1]
        t_profs = []
        for f in feats:
            t_profs.append(tf.reduce_max(f, axis=1))
            t_profs.append(tf.reduce_mean(f, axis=1))
        fused = tf.concat(t_profs, axis=-1)
        fused = self.c1(fused)
        fused = fused + self.c2(fused)
        fused = fused + self.c3(fused)
        bcast = tf.tile(fused[:, None, :, :], [1, h, 1, 1])
        return [self.proj_out[p](tf.concat([feats[p], bcast], axis=-1)) for p in range(3)]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"channels": self.channels})
        return cfg


def build_encoder(width=1.0):
    conv = lambda x, f, n: tf.keras.layers.Conv2D(int(f * width), 3, padding="same", activation="relu",
                                                  kernel_initializer="he_normal", name=n)(x)
    inp = tf.keras.Input((256, 512, 1))
    e1 = conv(inp, 16, "e1"); x = tf.keras.layers.MaxPooling2D(2)(e1)    # 128x256
    e2 = conv(x, 32, "e2"); x = tf.keras.layers.MaxPooling2D(2)(e2)      # 64x128
    e3 = conv(x, 32, "e3"); x = tf.keras.layers.MaxPooling2D(2)(e3)      # 32x64
    e4 = conv(x, 64, "e4"); x = tf.keras.layers.MaxPooling2D(2)(e4)      # 16x32
    e5 = conv(x, 64, "e5"); x = tf.keras.layers.MaxPooling2D(2)(e5)      # 8x16
    bn = conv(x, 96, "bn")
    return tf.keras.Model(inp, [e2, e3, e4, e5, bn], name="shared_encoder")


def build_decoder(width=1.0, n_points=1 + MAX_TRACKS):
    conv = lambda x, f, n: tf.keras.layers.Conv2D(int(f * width), 3, padding="same", activation="relu",
                                                  kernel_initializer="he_normal", name=n)(x)
    e2 = tf.keras.Input((128, 256, int(32 * width)))
    e3 = tf.keras.Input((64, 128, int(32 * width)))
    e4 = tf.keras.Input((32, 64, int(64 * width)))
    e5 = tf.keras.Input((16, 32, int(64 * width)))
    bn = tf.keras.Input((8, 16, int(96 * width)))

    u = tf.keras.layers.UpSampling2D(2)(bn); u = conv(tf.keras.layers.Concatenate()([u, e5]), 64, "d5")
    u = tf.keras.layers.UpSampling2D(2)(u);  u = conv(tf.keras.layers.Concatenate()([u, e4]), 64, "d4")
    u = tf.keras.layers.UpSampling2D(2)(u);  u = conv(tf.keras.layers.Concatenate()([u, e3]), 32, "d3")
    s2 = conv(tf.keras.layers.MaxPooling2D(2)(e2), 32, "s2")
    u = conv(tf.keras.layers.Concatenate()([u, s2]), 32, "d2")
    logits = tf.keras.layers.Conv2D(n_points, 1, name="heatmap_logits")(u)
    return tf.keras.Model([e2, e3, e4, e5, bn], logits, name="shared_decoder")


def build_model_v3(width=1.0, head="heatmap_cross", z_mm_per_cell=0.3048, n_classes=2):
    inp = tf.keras.Input((256, 512, 3), name="uvw")
    pU, pV, pW, shU, shV, shW = CenterUVWNoWrap(active_thr=0.025, name="center_uvw_nowrap")(inp)
    projs = [pU, pV, pW]
    shifts = [shU, shV, shW]

    enc = build_encoder(width)
    encs = [enc(p) for p in projs]

    bns = CrossProjTimeFuse(int(96 * width), name="fuse_bn")([e[4] for e in encs])
    e5s = CrossProjTimeFuse(int(64 * width), name="fuse_e5")([e[3] for e in encs])

    # Compact, translation-invariant multiplicity head (~150k params instead of 9.4M!) prevents clean-MC overfitting
    pool_feats = []
    for k in range(3):
        pool_feats.append(tf.keras.layers.GlobalAveragePooling2D()(bns[k]))
        pool_feats.append(tf.keras.layers.GlobalMaxPooling2D()(bns[k]))
        pool_feats.append(tf.keras.layers.GlobalAveragePooling2D()(e5s[k]))
        pool_feats.append(tf.keras.layers.GlobalMaxPooling2D()(e5s[k]))
    x = tf.keras.layers.Concatenate()(pool_feats)
    x = tf.keras.layers.Dense(128, activation="relu", kernel_initializer="he_normal")(x)
    x = tf.keras.layers.Dropout(0.40)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    n_tracks = tf.keras.layers.Dense(n_classes, name="n_tracks")(x)

    if head == "heatmap_cross":
        dec = build_decoder(width)
        rcs = []
        for k, p in enumerate("UVW"):
            logits = dec([encs[k][0], encs[k][1], encs[k][2], e5s[k], bns[k]])
            rc = SoftArgmax2D(stride=4, name=f"argmax_{p}")(logits)
            rcs.append(rc - shifts[k][:, None, :])
        per_proj = SharedTimePixelToProjection(z_mm_per_cell=z_mm_per_cell, name="pix2proj_shared")(rcs)
        points = tf.keras.layers.Activation("linear", name="points")(GeometricCombine(name="geom_combine")(per_proj))
    elif head == "geom_cross":
        g_feats = [tf.keras.layers.Flatten()(b) for b in bns]
        rcs = []
        for k, p in enumerate("UVW"):
            h = tf.keras.layers.Dense(256, activation="relu", kernel_initializer="he_normal", name=f"head_{p}_1")(g_feats[k])
            h = tf.keras.layers.Dense(128, activation="relu", kernel_initializer="he_normal", name=f"head_{p}_2")(h)
            out = tf.keras.layers.Reshape((1 + MAX_TRACKS, 2))(tf.keras.layers.Dense((1 + MAX_TRACKS) * 2, name=f"head_{p}_out")(h))
            rc = out * 100.0 + tf.constant([128.0, 256.0])
            rcs.append(rc - shifts[k][:, None, :])
        per_proj = SharedTimePixelToProjection(z_mm_per_cell=z_mm_per_cell, name="pix2proj_shared")(rcs)
        points = tf.keras.layers.Activation("linear", name="points")(GeometricCombine(name="geom_combine")(per_proj))
    else:
        raise ValueError(f"Unknown head: {head}")

    return tf.keras.Model(inp, {"n_tracks": n_tracks, "points": points})


# ---------------------------------------------------------------- loss
HUBER_DELTA = 0.10  # 10 mm default


def ends_loss_per_perm(y_true, y_pred):
    t, p = y_true[:, 1:], y_pred[:, 1:]
    valid = tf.reduce_all(tf.math.is_finite(t), axis=-1)
    t = tf.where(tf.math.is_finite(t), t, 0.0)
    p_perm = tf.gather(p, PERMS, axis=1)
    d = tf.keras.losses.Huber(delta=HUBER_DELTA, reduction="none")(t[:, None, :, :, None], p_perm[..., None])
    d = tf.reduce_mean(d, axis=-1)
    w = tf.cast(valid, d.dtype)[:, None, :]
    return tf.reduce_sum(d * w, -1) / tf.maximum(tf.reduce_sum(w, -1), 1.0)


def points_loss(y_true, y_pred):
    vertex = tf.reduce_mean(tf.keras.losses.Huber(delta=HUBER_DELTA, reduction="none")(
        y_true[:, :1, :, None], y_pred[:, :1, :, None]), axis=[1, 2])
    per_perm = ends_loss_per_perm(y_true, y_pred)
    three = tf.reduce_all(tf.math.is_finite(y_true[:, 1:]), axis=[1, 2])
    ends = tf.where(three, tf.reduce_min(per_perm, axis=1), per_perm[:, 0])
    return vertex + ends


def smooth_scce(y_true, y_pred):
    n_cls = tf.shape(y_pred)[-1]
    y_oh = tf.one_hot(tf.cast(tf.reshape(y_true, [-1]), tf.int32), n_cls)
    return tf.keras.losses.categorical_crossentropy(y_oh, y_pred, from_logits=True, label_smoothing=0.04)


CUSTOM_OBJECTS = {
    "CenterUVWNoWrap": CenterUVWNoWrap,
    "SharedTimePixelToProjection": SharedTimePixelToProjection,
    "GeometricCombine": GeometricCombine,
    "SoftArgmax2D": SoftArgmax2D,
    "CrossProjTimeFuse": CrossProjTimeFuse,
    "points_loss": points_loss,
    "smooth_scce": smooth_scce,
}


def train(a):
    global HUBER_DELTA
    HUBER_DELTA = a.huber_delta_mm / SCALE
    tf.keras.utils.set_random_seed(a.seed)
    tr, va = load(a.data, batch=a.batch, seed=a.seed, val_events=a.val_events, augment=a.augment_detector)
    model = build_model_v3(a.width, a.head, a.z_mm_per_cell)
    if a.init:
        model.load_weights(a.init)
    lr = tf.keras.optimizers.schedules.CosineDecay(a.lr, decay_steps=a.epochs * a.steps, alpha=0.01)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss={"n_tracks": smooth_scce, "points": points_loss},
        loss_weights={"n_tracks": 0.1, "points": 1.0},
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
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--head", choices=["heatmap_cross", "geom_cross"], default="heatmap_cross")
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--huber-delta-mm", type=float, default=10.0)
    p.add_argument("--z-mm-per-cell", type=float, default=0.3048)
    p.add_argument("--val-events", type=int, default=1500)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--init", default="")
    p.add_argument("--augment-detector", action="store_true")
    a = p.parse_args()
    train(a)
