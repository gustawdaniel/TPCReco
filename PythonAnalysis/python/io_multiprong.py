"""ROOT -> tf.data conversion for events with a variable number of tracks (2-prong alpha+C, 3-prong 3 alpha).

io_functions.convertROOT assumes every event has exactly 2 segments (fixed (3,3) target, .to_numpy() on
regular arrays). Here segments are padded to MAX_TRACKS and the real count is stored next to them.

One dataset element is a dict:
    features : (nStrips, nTimeSlices, nProj) float32  U/V/W charge maps, normalised to max = 1 (as in io_functions)
    sim      : (1 + MAX_TRACKS, 3) float32            [vertex, end_1, ..., end_MAX_TRACKS] in mm, NaN-padded
    reco     : (1 + MAX_TRACKS, 3) float32            same for the classical TPCReco reconstruction
    n_sim    : int32                                  number of generated tracks
    n_reco   : int32                                  number of tracks found by the classical reconstruction
"""
import awkward as ak
import numpy as np
import tensorflow as tf
import uproot

from io_functions import nProj, nStrips, nTimeSlices

MAX_TRACKS = 3
STEP_SIZE = 500  # entries; the sim and reco iterations below must use identical steps to stay aligned

simFields = ["SimEvent/mySegments/mySegments.myStart", "SimEvent/mySegments/mySegments.myEnd", "Event/myChargeArray*"]
# uproot takes the first branch with a given name, so RecoEvent has to be read through an explicit path
recoFields = ["mySegments/mySegments.myStart", "mySegments/mySegments.myEnd"]


def _points(array):
    """Vertex (start of the first segment) + segment ends, padded to MAX_TRACKS with NaN."""
    def xyz(branch):
        v = array[branch]
        return np.stack([ak.to_numpy(ak.fill_none(ak.pad_none(v[c], MAX_TRACKS, axis=1, clip=True), np.nan))
                         for c in ("fX", "fY", "fZ")], axis=-1)  # (N, MAX_TRACKS, 3)

    start, end = xyz("mySegments.myStart"), xyz("mySegments.myEnd")
    n = ak.to_numpy(ak.num(array["mySegments.myStart"]["fX"], axis=1)).astype(np.int32)
    return np.concatenate([start[:, :1], end], axis=1).astype(np.float32), np.minimum(n, MAX_TRACKS)


def _features(array):
    field = [f for f in array.fields if "myChargeArray" in f][0]
    x = np.sum(array[field].to_numpy().astype(np.float32), axis=2)
    x = np.moveaxis(x, 1, -1)
    m = np.amax(x, axis=(1, 2, 3), keepdims=True)
    m[m == 0] = 1.0
    return x / m


def generator(files):
    sim_iter = uproot.iterate([f + ":TPCData" for f in files], step_size=STEP_SIZE, filter_name=simFields, library="ak")
    reco_iter = uproot.iterate([f + ":TPCData/RecoEvent" for f in files], step_size=STEP_SIZE, filter_name=recoFields, library="ak")
    for sim, reco in zip(sim_iter, reco_iter):
        sim_pts, n_sim = _points(sim)
        reco_pts, n_reco = _points(reco)
        feats = _features(sim)
        for i in range(len(n_sim)):
            yield {"features": feats[i], "sim": sim_pts[i], "reco": reco_pts[i], "n_sim": n_sim[i], "n_reco": n_reco[i]}


SIGNATURE = {
    "features": tf.TensorSpec((nStrips, nTimeSlices, nProj), tf.float32),
    "sim": tf.TensorSpec((1 + MAX_TRACKS, 3), tf.float32),
    "reco": tf.TensorSpec((1 + MAX_TRACKS, 3), tf.float32),
    "n_sim": tf.TensorSpec((), tf.int32),
    "n_reco": tf.TensorSpec((), tf.int32),
}


def convertROOT(rootFiles, outputDir):
    dataset = tf.data.Dataset.from_generator(lambda: generator(rootFiles), output_signature=SIGNATURE)
    dataset.save(outputDir, compression="GZIP")


def _merged2prong(e):
    """MergedEvent element (ROOT_to_TFRecord.ipynb: {"sim": (features, target), "reco": (...)}, target = (3 xyz,
    3 points [vertex, alpha end, carbon end])) -> element in the format of this module."""
    nan_row = tf.fill((1, 3), np.nan)

    def pts(t):
        return tf.concat([tf.transpose(tf.reshape(t, (3, 3))), nan_row], axis=0)

    return {"features": tf.reshape(e["sim"][0], (nStrips, nTimeSlices, nProj)), "sim": pts(e["sim"][1]),
            "reco": pts(e["reco"][1]), "n_sim": tf.constant(2, tf.int32), "n_reco": tf.constant(2, tf.int32)}


def openDataset(path):
    """Load a dataset written by convertROOT, or a 2-prong MergedEvent dataset converted on the fly."""
    ds = tf.data.Dataset.load(path, compression="GZIP")
    return ds.map(_merged2prong) if isinstance(ds.element_spec.get("sim"), tuple) else ds


def countEvents(path):
    """Number of events in a saved dataset. Datasets written from a generator have unknown cardinality,
    so they are counted once and the result is cached in <path>/n_events."""
    import os
    cache = os.path.join(path, "n_events")
    if os.path.exists(cache):
        return int(open(cache).read())
    ds = openDataset(path)
    n = int(ds.cardinality()) if ds.cardinality() >= 0 else int(ds.map(lambda e: 0).reduce(0, lambda a, _: a + 1))
    try:
        open(cache, "w").write(str(n))
    except OSError:
        pass
    return n


if __name__ == "__main__":
    import argparse, glob, os

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pattern", help="glob of ROOT files, e.g. '~/data/3alpha_Be8/*.root'")
    p.add_argument("output", help="output directory; one saved tf.data.Dataset per ROOT file is written inside it")
    p.add_argument("--max-files", type=int, default=0, help="stop after converting N readable files (0 = all)")
    a = p.parse_args()
    # One output dataset per ROOT file keeps memory bounded by a single file; unreadable files
    # (e.g. generator jobs killed before closing the file) are skipped.
    done = 0
    for f in sorted(glob.glob(os.path.expanduser(a.pattern))):
        if a.max_files and done >= a.max_files:
            break
        out = os.path.join(os.path.expanduser(a.output), os.path.basename(f).replace(".root", ""))
        if os.path.exists(out):
            print("exists, skipping:", out)
            continue
        try:
            n = uproot.open(f)["TPCData"].num_entries
        except Exception as e:
            print("unreadable, skipping:", f, type(e).__name__)
            continue
        convertROOT([f], out)
        saved = countEvents(out)
        print(f"{os.path.basename(f)}: {n} in ROOT, {saved} saved -> {out}", flush=True)
        done += 1
    print(f"converted {done} files")
