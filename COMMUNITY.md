# Technical credits

## Registration and sampling

The [Vesuvius Challenge registration pipeline](https://github.com/ScrollPrize/villa/tree/9ee16ebed686ee367225fb700c64758f603a9459/foundation/volume-registration/pipeline) supplies the transform format and the reference evaluator used for the coordinate checks. The CT scans and surface predictions are described in the [data credits](REPRODUCE.md#data-credits).

[vivogf’s Villa issue 3213](https://github.com/ScrollPrize/villa/issues/3213) reports the parser failure, gives the test centres and describes the first-order tangent bound. [milkem223](https://github.com/ScrollPrize/villa/issues/3213#issuecomment-8188664951) explains forward sampling and label validity. ScrollWarp uses a [second-order expansion](METHOD.md) with separate treatment of nearby control points. Its [Zarr export](README.md#export-a-patch) is independent of Villa’s loader.

## Training and test inputs

José Castillejo documented prior work on supervision masks and optimizer checks for cross-frame training. The [ScrollWarp example](TRAINING.md) uses its own dataset reader, explicit grid steps, class mapping and masking policy.

Gabriele Nassar’s [Vesuvius Scroll Label Transfer](https://github.com/GabrieleNassar/Vesuvius-Scroll-Label-Transfer/tree/4c127315049a6aaca0661099c387c4dd5bcbcf1e) describes binary target packing. The optional [four-epoch experiment](TRAINING.md#native-pherc0841-replay) reads two verified JSON records from its archive to select windows and check data hashes. The experiment times only ScrollWarp’s own cache settings.

The core package runs with NumPy, SciPy and Zarr. Its C++ loop is optional. It bundles no third-party project code. See the [project license](LICENSE) and the [reproduction guide](REPRODUCE.md).
