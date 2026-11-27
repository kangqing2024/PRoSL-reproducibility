# PRoSL paper code and reproducibility

Minimal code release accompanying *Evaluating biological scores beyond partner degree in gene-held-out synthetic lethal partner ranking*.

- `prosl/`: gene-held-out training, partner-degree calibration, scoring, and evaluation.
- `preparation/` and `manifests/`: input reconstruction, split preparation, source URLs, and benchmark fingerprints.
- `analysis/`: verification of frozen benchmark scores, fixed-budget results, and exploratory external endpoints.
- `examples/` and `tests/`: a synthetic input generator and protocol tests.

The model and benchmark release used in the study was PRoSL v0.3.1 (`b494d64`). The revised reviewer replay was introduced in `77dacb1`, with exploratory endpoint replay added in `f4abfcc`. The commit identifiers track the research source versions. This repository contains the selected publication snapshot.

## Replay the reported comparisons

Obtain `PRoSL-reviewer-replay.zip` from the paper's supplementary files. It supplies the frozen scores, input manifests, and offline verification inputs. Use Python 3.11 or newer.

~~~sh
python -m pip install numpy pandas scipy scikit-learn
python -m analysis.reviewer_replay /path/to/PRoSL-reviewer-replay.zip
python -m analysis.endpoint_sensitivity /path/to/PRoSL-reviewer-replay.zip
~~~

The first command after installation verifies the matched cold-start comparisons, paralogue exclusion, fusion variants, and measured-screen results. The second reproduces the continuous-GI and relaxed-threshold sensitivity results. Both replay commands run on CPU without downloading data. See the archive README for its additional checks.

## Try the training and scoring code

~~~sh
python -m pip install -r requirements.txt
python -m unittest tests.test_protocol
python -m examples.make_example example
python -m prosl.train --graphs example/graphs.npz --ppi example/ppi.npz --membership example/modules.npz --splits example/splits.npz --output example/fold1.npz
python -m prosl.evaluate example/fold1.npz example/splits.npz
~~~

The example uses synthetic data. For benchmark input fields, consult the preparation scripts and the source manifests. Full benchmark data, frozen predictions, and trained weights are distributed separately from this code repository.
