# imvs

**IMVS: Interactive Medical Volume Segmentation with Test-Time Adaptation**

> **Alpha (0.1.0).** `segment` and `interactive_segment` run the real model. Propagation is still a placeholder:
> `propagate` repeats the first slice's mask and warns, and `interactive_segment_and_propagate` does the same after a
> real `interactive_segment` on the first slice.
>
> **Research use only. Not a medical device.**

[Paper (arXiv:2609.16775)](https://arxiv.org/abs/2609.16775) · [Weights (Hugging Face)](https://huggingface.co/AbhilakshSinghReen/imvs) · [Source](https://github.com/AbhilakshSinghReen/imvs) · [Issues](https://github.com/AbhilakshSinghReen/imvs/issues)

## Install

```bash
pip install imvs
```

Requires Python 3.12 or newer. Installs PyTorch, torchvision, segmentation-models-pytorch, `opencv-python-headless`,
huggingface_hub and a few smaller packages.

- **PyTorch:** if you need a specific build (CPU-only, or a particular CUDA version), install `torch` and `torchvision`
  from [pytorch.org](https://pytorch.org) first. If both are already installed, pip keeps them.
- **OpenCV:** `opencv-python-headless` and `opencv-python` both provide `cv2` and conflict if installed together.

The first time you create an `IMVS`, it downloads about 96 MB of model weights from
[Hugging Face](https://huggingface.co/AbhilakshSinghReen/imvs) and caches them, so later runs don't download again.
No Hugging Face account or token is needed. `huggingface_hub` may print a warning suggesting you set `HF_TOKEN`; you can
ignore it.

## Usage

```python
import numpy as np
from imvs import IMVS, IMVSConfig

imvs = IMVS(IMVSConfig())
imvs.set_window(window_level=40, window_width=400)  # e.g. a CT soft-tissue window

volume = ...  # (num_slices, rows, cols) array of raw intensities, any numeric dtype

# segment one slice
mask = imvs.segment(volume[40])

# correct it with scribbles: channel 0 adds foreground, channel 1 marks background
scribbles = np.zeros((2, *volume.shape[1:]), dtype=np.uint8)
scribbles[0, 100:110, 100:200] = 1
scribbles[1, 300:310, 100:200] = 1
mask = imvs.interactive_segment(volume[40], scribbles, region_growing_delta=20.0)

# placeholder in 0.1.0: repeats the first slice's mask on every slice (and warns)
mask_nd_arr = imvs.propagate(volume[40:60], mask)

# placeholder in 0.1.0: the real interactive_segment on the first slice, then the placeholder propagate
mask_nd_arr = imvs.interactive_segment_and_propagate(volume[40:60], scribbles, region_growing_delta=20.0)
```

All masks are `uint8` arrays with values 0 and 1, the same rows and cols as the input.

### Inputs

All arrays are NumPy arrays.

| Argument | Shape | Notes |
|---|---|---|
| `slice` | `(rows, cols)` | raw intensities; windowed with the window from `set_window` |
| `slice_nd_arr` | `(num_slices, rows, cols)` | slice 0 is the one the mask belongs to |
| `scribbles` | `(2, rows, cols)`, `uint8` | channel 0 foreground, channel 1 background; any nonzero value counts as marked |
| `first_slice_mask` | `(rows, cols)`, `uint8`, 0/1 | the mask for `slice_nd_arr[0]` |
| `region_growing_delta` | a Python `int` or `float` ≥ 0 | scribble expansion tolerance, in windowed 0-255 units |

### Configuration

```python
IMVSConfig(device=None)
```

| Option | Values | Default |
|---|---|---|
| `device` | `"cpu"`, `"cuda"` or `None` | `None`: CUDA when PyTorch can see a GPU, otherwise CPU |

Apple Silicon GPUs (MPS) are not supported yet; Macs run on the CPU.

### Offline use and containers

The weights are cached in the standard Hugging Face cache (`~/.cache/huggingface` by default; set `HF_HOME` or
`HF_HUB_CACHE` to move it). Each `imvs` release loads one fixed version of the weights, so once they are cached,
creating an `IMVS` makes no network requests. A read-only cache works too.

To keep the weights across container restarts, point the cache at a persistent folder or volume:

```bash
export HF_HOME=/path/to/persistent/folder
export HF_HUB_OFFLINE=1  # optional: fail immediately instead of retrying for about 20 s when the weights are missing
```

### Errors

| Error | Raised when |
|---|---|
| `IMVSInputError` (a `ValueError`) | an input has the wrong shape, dtype or value |
| `IMVSWindowNotSetError` (a `RuntimeError`) | a method is called before `set_window` |
| `IMVSConfigError` (a `ValueError`) | by `IMVS(...)`: `device` is not `"cpu"`, `"cuda"` or `None`, or is `"cuda"` without a GPU |
| `IMVSWeightsNotFoundError` (a `RuntimeError`) | by `IMVS(...)`: the weights aren't cached and can't be downloaded (no network, or `HF_HUB_OFFLINE=1`) |

Other download problems, such as a cache folder that can't be written, raise the underlying `huggingface_hub` or OS
error.

### What 0.1.0 returns

- `segment`: the model's prediction for the slice.
- `interactive_segment`: expands the scribbles, fine-tunes the model on the corrected mask (test-time adaptation)
  and returns the new prediction. The adapted model is kept, so later `segment` calls use it. The result is the
  model's prediction, so scribbled pixels are not guaranteed to be inside or outside it. A call runs up to 100
  fine-tuning steps: about 20 s on a fast CPU, longer on smaller machines.
- `propagate`: a placeholder that repeats the first slice's mask on every slice, with a warning.
- `interactive_segment_and_propagate`: the real `interactive_segment` on the first slice, then the placeholder
  `propagate`.

Each `IMVS` instance keeps its own adapted model. Use a new instance per volume.

## Citation

```bibtex
@article{reen2026imvs,
  title   = {IMVS: Interactive Medical Volume Segmentation with Test-Time Adaptation - A New Method for Annotating Radiology Datasets},
  author  = {Reen, Abhilaksh Singh and Borkar, Kushal and Mahapatra, Ritvik},
  journal = {arXiv preprint arXiv:2609.16775},
  year    = {2026},
  note    = {Accepted at the HAIC Workshop, MICCAI 2026}
}
```

## License

- **Code:** Apache-2.0.
- **Model weights:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only,
  with attribution and share-alike. They are downloaded separately from
  [Hugging Face](https://huggingface.co/AbhilakshSinghReen/imvs), not shipped in this package. `imvs` needs them to
  run, so their terms apply whenever you use it.
