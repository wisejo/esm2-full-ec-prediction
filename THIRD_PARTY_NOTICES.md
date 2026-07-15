# Third-Party Notices

This project uses third-party packages installed separately through
`requirements.txt`. Those packages remain subject to their own licenses.

## ESM-2

The model architecture uses the pretrained
`facebook/esm2_t33_650M_UR50D` protein language model. ESM source code is
provided by Meta Platforms, Inc. and affiliates under the MIT License:

- <https://github.com/facebookresearch/esm>
- <https://huggingface.co/facebook/esm2_t33_650M_UR50D>

This repository does not redistribute ESM-2 model weights. They are downloaded
separately by the Hugging Face `transformers` library when the model is loaded.

## Python Dependencies

The runtime also depends on PyTorch, Hugging Face Transformers, NumPy, pandas,
scikit-learn, and Matplotlib. Their source code and license terms are available
from their respective upstream projects. No dependency source code is vendored
in this repository.

## Data And Checkpoints

The raw protein dataset, processed sequence splits, complete prediction file,
and trained checkpoint are not distributed in this repository. Their use and
redistribution remain subject to the terms of their original sources.
