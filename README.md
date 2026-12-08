# PRoSL paper code and reproducibility

Code accompanying *Evaluating biological scores beyond partner degree in gene-held-out synthetic lethal partner ranking*.

## Obtain the publication version

Use the immutable commit linked in the paper, or the publication release:
https://github.com/kangqing2024/PRoSL-reproducibility/releases/tag/tcbb-submission-v1

The release supplies PRoSL-reviewer-replay.zip with frozen predictions, input manifests and offline replay inputs. Historical identifiers v0.3.1 (b494d64), revised replay 77dacb1 and endpoint replay f4abfcc record earlier research-source versions. The publication snapshot is the retrievable version in this repository.

## Replay the reported comparisons on CPU

Use Python 3.11 or newer. Download PRoSL-reviewer-replay.zip from the release or obtain the identical file from the paper's supplementary material. Run commands from the repository root:

~~~sh
python -m pip install numpy pandas scipy scikit-learn
python -m analysis.reviewer_replay /path/to/PRoSL-reviewer-replay.zip
python -m analysis.endpoint_sensitivity /path/to/PRoSL-reviewer-replay.zip
~~~

The first replay verifies matched cold-start comparator coverage, validation weights, AP, paralogue exclusion, alternative fusion rules, measured-screen summaries and paired intervals. The second prints the continuous-GI and relaxed HCT116 endpoint results. Both run offline on CPU once the dependencies and archive are present.

requirements-replay.txt records the exact dependency versions used for the publication replay checks with CPython 3.13.5 on Windows AMD64. For that environment:

~~~sh
python -m pip install -r requirements-replay.txt
~~~

Other supported Python environments may require different compatible dependency versions. The archive README describes the additional bundled checks.

## Train and score a synthetic example

~~~sh
python -m pip install -r requirements.txt
python -m unittest tests.test_protocol
python -m examples.make_example example
python -m prosl.train --graphs example/graphs.npz --ppi example/ppi.npz --membership example/modules.npz --splits example/splits.npz --output example/fold1.npz
python -m prosl.evaluate example/fold1.npz example/splits.npz
~~~

The synthetic example checks the single-unseen-gene training and evaluation entry points. The default device is CPU. CUDA training can be requested with --device cuda. requirements-tested.txt records the full environment used for these checks, including the CUDA PyTorch build and analysis dependencies.

## Prepare the historical benchmark inputs

Obtain the exact source files named in manifests/sources.json from the listed providers and place them in a raw-data directory. The preparation command checks SHA-256 before constructing inputs and verifies derived benchmark fingerprints. Current database downloads may differ from the archived versions. Preserve the original files when reproducing the historical inputs.

~~~sh
python -m preparation.prepare_inputs /path/to/raw /path/to/prepared
python -m preparation.prepare_splits /path/to/prepared/graphs.npz /path/to/splits
python -m prosl.train --graphs /path/to/prepared/graphs.npz --ppi /path/to/prepared/ppi.npz --membership /path/to/prepared/modules.npz --splits /path/to/splits/CV2.npz --fold 1 --output /path/to/fold1.npz
python -m prosl.evaluate /path/to/fold1.npz /path/to/splits/CV2.npz --fold 1
~~~

The split command reconstructs Original (CV2.npz) and Repeat (repeat.npz), with fingerprint checks. Run the desired fold using --fold 1, 2 or 3 and a distinct output path.

The public training entry point covers the single-unseen-gene reference scorer. The reviewer archive supplies the saved validation/test scores and records for the reported comparisons, including Third-partition and historical Human results. Full numerical replay uses these frozen predictions. Pretrained endpoint checkpoints are currently not included in this release. End-to-end retraining of every comparator and specialized ablation requires the corresponding experiment implementations and historical inputs.

## Repository layout

- prosl/ contains training, degree calibration, prediction, evaluation and the single-head control.
- preparation/ and manifests/ contain input reconstruction, split preparation, source URLs and fingerprints.
- analysis/ contains frozen-score verification and endpoint sensitivity.
- examples/ and tests/ contain the synthetic input generator and protocol tests.

The evaluation code groups tied scores for AP. Top-ten metrics use ascending partner identifier for score ties and eligible lists longer than ten. Checkpoint metadata binds inference to the fitted fold and gene ordering.

## License and data

Original code is released under the MIT License in LICENSE. Biological data remain subject to the terms of their respective providers. The source manifest records provenance; the code license grants no rights to third-party datasets. Please cite the PRoSL paper and the relevant data-source publications when reporting analyses using these materials.
