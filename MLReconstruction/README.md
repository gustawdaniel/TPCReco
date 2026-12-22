# ML reconstruction: tracks from a CNN (alpha + carbon and three alphas)

**Work in progress, for tests only.** The networks will be replaced by newer ones.

With `reconstruction.mlTrack: true` the vertex and the prong ends are taken directly from a TensorFlow model.
The 3D line fit and the dE/dx fit are not run. The default is `false`: the usual reconstruction is unchanged.
If the model cannot be loaded, the usual reconstruction is run.

## Run

```bash
tpcReco MLReconstruction/config/config_mlTrack_130mbar.json \
  --reconstruction.tfModelPath /path/to/cnn3prong_130mbar_1764V \
  --input.dataFile <GRAW files> \
  --input.geometryFile geometry_ELITPC_130mbar_1764Vdrift_25MHz.dat \
  --beamParameters.energy 9.85 --output.recoTree true
```

The model depends on the drift voltage (the time cell in mm is part of the model):

| model | geometry | time cell |
|---|---|---|
| `cnn3prong_130mbar_1764V` | `geometry_ELITPC_130mbar_1764Vdrift_25MHz.dat` | 0.200 mm |
| `cnn3prong_130mbar_1372V` | `geometry_ELITPC_130mbar_1372Vdrift_25MHz.dat` | 0.156 mm |

The models are not in the repository (15 MB each).
A newer network is used by changing `tfModelPath` only.

## Model interface

* Input `serving_default_input_image` `[1, 256, 512, 3]`: strip x time cell for U, V, W after the hit filter
  (`output.mlHitFilter`), negative cells set to 0, divided by the maximum.
* Output `[1, 13]`, mm: `x(v, e1, e2)`, `y(v, e1, e2)`, `z(v, e1, e2)`, P(three prongs), `x, y, z` of `e3`.
  v = vertex, e1..e3 = prong ends.
* P > 0.5: three alphas, longest first. Otherwise alpha (longer prong) + carbon.
* Models with the old output `[1, 9]` work as before, and give two prongs with `mlTrack`.

## Networks and training

The model is the median of four networks (~0.9 M parameters each) which differ only in the random seed.

* Simulation: 130 mbar CO2, 1764 V, flat in energy, with the measured time response (peaking time 409 ns, slow tail
  6.5 % / 4.23 us, response delay subtracted) and a 0.04 MeV trigger threshold; alpha + C, 3 alpha via 8Be and
  3 alpha democratic.
* 22 epochs of 500 steps, batch 32, Adam, learning rate 1e-3 with cosine decay, Huber loss for the points (6 mm). The last epoch is used.
* Noise (10-22 ADC) and a hit filter with a random threshold (25-45 ADC) are added during training.

## Limits

* Only 130 mbar. No protons: every event is alpha + C or three alphas.
* No momentum balance is applied, so off-beam tracks are not forced to the beam kinematics.
* The error of the points is not estimated.
* The hit filter (`output.mlHitFilter`, default `threshold`) also acts on noiseless simulation. There it makes the longest track
  about 1.5 mm shorter than without the filter. For simulation without noise use `--output.mlHitFilter none`.
* The hypothesis fit loss, the dE/dx histogram and the diffusion are not filled.

## Checks (22 Dec 2026)

* 9.85 and 8.66 MeV data, 150 events each: same points and track type as the Python code (within 0.01 mm).
* `mlTrack: false`: same tracks as devel_AK 2be7d7dc (150 events in each of 5 sets).
* Unit tests: 33 of 33 pass. Build with `-DBUILD_TEST=ON` and run `make install` before `ctest`: two tests read the GRAW files
  installed in `testData`.
* Speed on two CPU cores: 1.0-2.3 events/s, classical reconstruction with `threeProngFit` 0.7-1.1 events/s. GPU not measured.
