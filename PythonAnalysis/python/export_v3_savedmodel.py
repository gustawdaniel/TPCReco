#!/usr/bin/env python3
"""Export the flagship v3 ensemble (s1 + s3 + s4 + 3class) as a single drop-in TensorFlow SavedModel
compatible with TPCReco's C++ TensorFlow C API (signature 'serve').

Inside the exported graph:
  1. Clips negative pedestal noise (x >= 0) and normalizes x / max(x) per event.
  2. Runs all 4 v3 models (CenterUVWNoWrap + CrossProjTimeFuse + SharedTimePixelToProjection).
  3. Averages p(3-alpha) across all 4 models, exposes p_proton from the 3-class model.
  4. Aligns 3-prong endpoints to model 0 (minimum L2 over 6 permutations) and 2-prong endpoints by length.
  5. Computes robust coordinate-wise MEDIAN across the ensemble (tf.sort -> average of middle two for N=4).
"""
import argparse, os, sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, "/home/jovyan/ELITPC/TPCReco/PythonAnalysis/python")
sys.path.insert(0, "/home/jovyan/thesis/tools")
import train_multiprong_v3 as v3

PERMS = tf.constant([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], tf.int32)


def align_points(ref, p, is3):
    # 3-prong alignment: minimum L2 over 6 permutations of ends 1..3
    pp = tf.gather(p[:, 1:], PERMS, axis=1)  # (B, 6, 3, 3)
    cost = tf.reduce_sum(tf.norm(ref[:, None, 1:] - pp, axis=-1), axis=-1)  # (B, 6)
    best3 = tf.gather(pp, tf.argmin(cost, axis=1, output_type=tf.int32), axis=1, batch_dims=1)
    p3_aligned = tf.concat([p[:, :1], best3], axis=1)

    # 2-prong alignment: long end at index 1, short end at index 2
    L0 = tf.norm(p[:, 1] - p[:, 0], axis=-1)
    L1 = tf.norm(p[:, 2] - p[:, 0], axis=-1)
    swap2 = L1 > L0
    e1 = tf.where(swap2[:, None], p[:, 2], p[:, 1])
    e2 = tf.where(swap2[:, None], p[:, 1], p[:, 2])
    p2_aligned = tf.stack([p[:, 0], e1, e2, p[:, 3]], axis=1)
    return tf.where(is3[:, None, None], p3_aligned, p2_aligned)


def build_export_model(model_paths):
    inp = tf.keras.Input((256, 512, 3), name="uvw")

    class V3Ensemble(tf.keras.layers.Layer):
        def __init__(self, paths, **kw):
            super().__init__(**kw)
            self.submodels = [
                tf.keras.models.load_model(p, custom_objects=v3.CUSTOM_OBJECTS, compile=False, safe_mode=False)
                for p in paths
            ]

        def call(self, x):
            x = tf.maximum(x, 0.0)
            x = x / tf.maximum(tf.reduce_max(x, axis=[1, 2, 3], keepdims=True), 1e-12)
            outs = [m(x, training=False) for m in self.submodels]
            p3_list, p_prot = [], None
            for o in outs:
                probs = tf.nn.softmax(o["n_tracks"], axis=-1)
                p3_list.append(probs[:, -1])
                if probs.shape[-1] == 3:
                    p_prot = probs[:, 0]
            p3 = tf.reduce_mean(tf.stack(p3_list, axis=0), axis=0)
            is3 = p3 > 0.5
            P = [o["points"] * v3.SCALE for o in outs]
            ref = align_points(P[0], P[0], is3)
            aligned = [ref] + [align_points(ref, p, is3) for p in P[1:]]
            stacked = tf.stack(aligned, axis=0)  # (M, B, 4, 3)
            sorted_p = tf.sort(stacked, axis=0)
            m_cnt = len(self.submodels)
            if m_cnt % 2 == 1:
                pts_med = sorted_p[m_cnt // 2]
            else:
                pts_med = 0.5 * (sorted_p[m_cnt // 2 - 1] + sorted_p[m_cnt // 2])
            res = {
                "points_mm": pts_med,
                "p_three_tracks": p3,
                "n_tracks": tf.where(is3, 3, 2),
            }
            if p_prot is not None:
                res["p_proton"] = p_prot
            return res

    return tf.keras.Model(inp, V3Ensemble(model_paths, name="v3_ensemble")(inp), name="tpc_v3_ensemble")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=[
        "/home/jovyan/thesis/runs/v3_hcross_drift_s1/model.keras",
        "/home/jovyan/thesis/runs/v3_hcross_drift_s3/model.keras",
        "/home/jovyan/thesis/runs/v3_hcross_drift_s4/model.keras",
        "/home/jovyan/thesis/runs/v3_3class_drift/model.keras",
    ])
    p.add_argument("--out", default="/home/jovyan/thesis/export/tpc_v3_ens4")
    a = p.parse_args()

    model = build_export_model(a.models)
    print(f"Built unified v3 ensemble export model: {model.count_params():,} total params")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    model.export(a.out)
    print("Exported SavedModel ->", a.out)

    # Verify reload via tf.saved_model.load (exact C++ SavedModel signature)
    loaded = tf.saved_model.load(a.out)
    x = np.random.rand(2, 256, 512, 3).astype(np.float32)
    y_py = model(x, training=False)
    y_sm = loaded.serve(tf.constant(x))
    diff_pts = float(np.max(np.abs(y_py["points_mm"].numpy() - y_sm["points_mm"].numpy())))
    diff_p3 = float(np.max(np.abs(y_py["p_three_tracks"].numpy() - y_sm["p_three_tracks"].numpy())))
    print(f"Reload check: keys={sorted(y_sm.keys())}, max_diff_pts={diff_pts:.2e}, max_diff_p3={diff_p3:.2e}")
    assert diff_pts < 1e-4 and diff_p3 < 1e-5, "SavedModel mismatch!"
    print("SavedModel verification PASSED!")


if __name__ == "__main__":
    main()
