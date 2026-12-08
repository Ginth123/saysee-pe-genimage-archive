# PE on GenImage: research archive

This archive preserves the **PE-only** experiment and its accepted v20 predictor. It does not contain the separate SaySee See reconstruction.

## Accepted v20 result

Frozen PE-Core-G14-448, four-step Gaussian blur-to-clear trajectory, and the unchanged two-layer real-only predictor trained with 24,000 genuine reference images. Mean over three real-reference split seeds and eight GenImage generators:

| Evaluation | AUROC | AP | Acc | bAcc |
| --- | ---: | ---: | ---: | ---: |
| Original GenImage, 100,000 images | 96.23% | 95.73% | 87.66% | 87.66% |
| Matched JPEG95, fixed 1,024-image diagnostic | 92.66% | 91.54% | 79.72% | 79.72% |

The original test has JPEG genuine images and PNG generated images. The 100,000-image test had already been inspected during development, so this is a development result, not a fresh held-out result. Acc equals bAcc because every evaluated stratum has equal numbers of genuine and generated images. The v22 last-visual-block fine-tuning pilot worsened all four metrics in the paired original-format and JPEG95 checks; it was **not** adopted. See [results](RESULTS.md), [v20 details](ref_expand_v20/RESULTS.md), and [v22 decision](pe_finetune_v22/RESULTS.md).

## Archive contents

- `ref_expand_v20/code/`: v20 acquisition, feature extraction, training and evaluation scripts.
- `server_code/`: supporting modules with their original server directory layout.
- `ref_expand_v20/results/seed*/models.joblib`: the three accepted real-only predictors, SHA-256 checked against the server originals.
- `ref_expand_v20/scores/`, `ref_expand_v20/*.json`: predictions, fixed sample manifests, calibration selections, and independent checks.
- `pe_finetune_v22/`: code and score arrays for the rejected fine-tuning diagnostic. Its 148 MB rejected checkpoint is stored separately as a [Release asset](https://github.com/Ginth123/saysee-pe-genimage-archive/releases/tag/pe-archive-2026-12-08), SHA-256 `ea10fce8160f2a9d2c44f55b045a857a8e378374219f34bf65efeab4198153a7`.
- `MANIFEST.json`: sizes and SHA-256 digests of archived files, plus the original PE checkpoint hash.

All 25 included Python files were SHA-256 matched against the corresponding scripts on the experiment server before archiving.

The scripts retain their original `/root/saysee_pe_v7` paths to preserve the executed configuration. Restore this directory layout or adapt those paths in a separate copy before rerunning. The `joblib` models use Python pickle serialization: load only from a trusted copy, and keep the supporting module versions available.

## External inputs

The original 9,677,371,030-byte [`PE-Core-G14-448.pt`](https://huggingface.co/facebook/PE-Core-G14-448/blob/main/PE-Core-G14-448.pt) is available from Meta on Hugging Face. Its SHA-256 is `516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f`. It is not duplicated here. The [official PE code](https://github.com/facebookresearch/perception_models) provides the encoder implementation.

Obtain GenImage images from the [official GenImage repository](https://github.com/GenImage-Dataset/GenImage), subject to its distribution terms. Image files and large intermediate PE feature caches are not included. The manifests contain paths, labels, source IDs, dimensions, and hashes to audit sample identity. Rebuilding features requires the original images and PE checkpoint.

This archive contains no login credentials or private documents. Public access to a repository does not grant a license to reuse code or other material unless its owner supplies one; upstream materials retain their own terms.
