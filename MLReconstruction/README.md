# ML reconstruction: alpha + carbon and three alphas from a CNN

**Work in progress, for tests only.** A newer network is used by changing `reconstruction.tfModelPath` only.

Two ways to use the model:

| config | track in the output | use |
|---|---|---|
| `config_mlClassify.json` | the usual reconstruction (line fit, dE/dx fit, diffusion), unchanged | separate two- and three-prong events |
| `config_mlTrack.json` | vertex and prong ends taken directly from the network | two- and three-prong tracks |

In both cases `trackTree` of `tpcReco` has the leaf `mlThreeProngProbability` (-1 if no model was run), e.g.
`trackTree->Draw("dEdxFitSigma", "mlThreeProngProbability>=0 && mlThreeProngProbability<0.5")` for two-prong events.
Without a model nothing changes in the reconstruction.

## Install and run

The model (13 MB) is not in the repository. It is downloaded to the `resources` directory by `make install` with

```bash
cmake -DDOWNLOAD_ML_MODEL=ON ...
```

or by hand: `getMLModel.sh <install>/resources` (source: https://thesis.gustawdaniel.com/models, SHA-256 checked).

```bash
# the TensorFlow library has to be found, on the FUW JupyterHub:
export LD_LIBRARY_PATH=$TENSORFLOW_ROOT/lib:$LD_LIBRARY_PATH   # /opt/soft/tensorflow-2.18.0/lib

tpcReco <install>/config/config_mlClassify.json --input.dataFile <GRAW files> \
  --input.geometryFile geometry_ELITPC_130mbar_1764Vdrift_25MHz.dat \
  --conditions.pressure 130 --beamParameters.energy 9.85
```

`conditions.pressure` and the geometry file have to be right: the image is scaled with the pressure and the drift velocity.
If the model is not found or does not match `outputDim`, a message is printed and the usual reconstruction is run,
also with `mlTrack`. `mlThreeProngProbability` is then -1.

## Range of validity

* **Photon energy 8.5-11.5 MeV**, tracks up to 104 mm at 130 mbar.
* **Do not use it for the 13.1 MeV runs.** The alpha is longer there than in the training (about 157 mm at 130 mbar), and the
  result is wrong: alpha end within 10 mm of the classical one in 4 % (190 mbar) and 14 % (250 mbar) of the events
  (O16 peak, 200 events each). The same images made smaller, so that the tracks are as long as in the training, give 64 % and 60 %.
  An older network trained at 190 and 250 mbar gives 92 % and 93 % in the same test. One network for all energies needs a new training.
* Pressure: training at 130 mbar. Other pressures are scaled to 130 mbar (ranges go as 1/p).
* No protons: every event is alpha + C or three alphas.
* No momentum balance is used, so tracks outside the beam are not forced to the beam kinematics.
* `mlTrack`: no dE/dx fit loss, no diffusion, no error of the points.
* The default hit filter also acts on noiseless simulation, and makes the longest track about 1.5 mm shorter.
  For simulation without noise use `--output.mlHitFilter none`.

## Accuracy

Longest track, simulation (130 mbar, 8.5-11.5 MeV), not used in the training, but from the same simulation as the training
sample. 150 events of each kind, no noise. Length: median difference and half of the 16-84 % range. Events with the right number of prongs.

| | right number of prongs | length - truth | median angle |
|---|---|---|---|
| alpha + C, CNN | 100 % | +0.2 ± 0.6 mm | 0.8° |
| alpha + C, classical | 91 % | +1.0 ± 1.0 mm | 1.6° |
| 3 alpha (8Be), CNN | 100 % | +0.5 ± 0.8 mm | 1.0° |
| 3 alpha (8Be), classical with `threeProngFit` | 78 % | -3.4 ± 1.8 mm | 1.9° |
| 3 alpha (democratic), CNN | 100 % | 0.0 ± 1.1 mm | 1.3° |
| 3 alpha (democratic), classical with `threeProngFit` | 51 % | -4.3 ± 1.3 mm | 3.2° |

With noise and the hit filter as in data, single networks have 95-99 % right number of prongs, ± 1.0-1.4 mm and 0.9-1.7°.

## Speed

CPU, one event at a time: CNN 1.0-3.1 events/s, classical 0.7-2.7 events/s (2-4 cores, laptop and FUW JupyterHub).
At 2 events/s one job processes about 70 000 events in 10 h. GPU and batches of events were not measured in TPCReco.

## Model interface

* Input `input_image` `[1, 256, 512, 3]`: strip x time cell for U, V, W after the hit filter (`output.mlHitFilter`),
  negative cells set to 0, divided by the maximum.
* Optional input `run_conditions` `[1, 2]`: pressure [mbar], time cell [mm]. Filled only if the model has it.
* Output `[1, 13]`, mm: `x(v, e1, e2)`, `y(v, e1, e2)`, `z(v, e1, e2)`, P(three prongs), `x, y, z` of `e3`.
  v = vertex, e1..e3 = prong ends. P > 0.5: three alphas, longest first. Otherwise alpha (longer prong) + carbon.
* Models with the output `[1, 9]` work as before.

## Training

The model is the median of four networks (0.9 M parameters each), which differ only in the random seed (`args_*.json`).

* **Simulation:** TPCReco, 130 mbar CO2, 1764 V, photon energy flat in 8.5-11.5 MeV, measured time response (peaking time 409 ns,
  slow tail 6.5 % / 4.23 us, response delay subtracted), trigger threshold 0.04 MeV. 12 318 alpha + C, 6 279 three-alpha (8Be) and
  6 329 three-alpha (democratic) events.
* **During training:** random noise (10-22 ADC), hit filter (25-45 ADC), gain differences between U, V, W, 64-strip crosstalk.
* **Loss:** Huber (6 mm) for the points, cross entropy for the number of prongs.
* **Settings:** 22 epochs of 500 steps, batch 32, Adam, learning rate 1e-3 with cosine decay. The last epoch is used.
* **Real data** and clicked labels are not used in the training.

The scripts, the settings of each network, an example of the simulation config and the export script are in the `training` directory of the model archive.

## Checks (22 Dec 2026)

* Clean build on the FUW JupyterHub (image `elitpc/tpcreco-with_tf`) with the model from the web page: 32 events of the 9.85 MeV data,
  same result as on another computer (0.0001 mm). `config_mlClassify.json`: tracks identical to the usual reconstruction.
* Same points as the Python code: 9.85 and 8.66 MeV data, 150 events each (previous export, same networks). The present export against
  Python, 20 events each at 110, 130, 190 and 250 mbar: within 0.03 mm.
* Unit tests: 34 of 34 pass on the FUW JupyterHub. Build with `-DBUILD_TEST=ON` and run `make install` before `ctest`.
