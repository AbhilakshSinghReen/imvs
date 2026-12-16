# imvs

**IMVS: Interactive Medical Volume Segmentation with Test-Time Adaptation**

> **Alpha (0.3.0).** `segment`, `interactive_segment` and `propagate` all run real models: a slice mask adaptor that
> learns from your scribbles, and a volume mask tracker that carries the mask through the following slices.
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

The first time you create an `IMVS`, it downloads about 156 MB of model weights from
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

# propagate a mask from the first slice of a stack through the rest (forward only)
mask_nd_arr = imvs.propagate(volume[40:60], mask)

# or, instead of the two calls above: interactive_segment on the first slice, then propagate
mask_nd_arr = imvs.interactive_segment_and_propagate(volume[40:60], scribbles, region_growing_delta=20.0)

# or, if you already have the corrected mask for the first slice: adapt to it directly, then propagate
mask_nd_arr = imvs.interactive_segment_with_propagate_custom_target(volume[40:60], corrected_mask)
```

All masks are `uint8` arrays with values 0 and 1, the same rows and cols as the input.

### Inputs

All arrays are NumPy arrays.

| Argument | Shape | Notes |
|---|---|---|
| `slice` | `(rows, cols)` | raw intensities; windowed with the window from `set_window` |
| `slice_nd_arr` | `(num_slices, rows, cols)` | raw intensities, windowed like `slice`; 1 to `max_propagation_slices` (25) slices; slice 0 is the one the mask belongs to |
| `scribbles` | `(2, rows, cols)`, `uint8` | channel 0 foreground, channel 1 background; any nonzero value counts as marked |
| `first_slice_mask` | `(rows, cols)`, `uint8`, 0/1 | the mask for `slice_nd_arr[0]` |
| `target_mask` | `(rows, cols)`, `uint8`, 0/1 | the mask to adapt the model towards for `slice_nd_arr[0]`; must be in the same orientation as the slice (IMVS can only check its shape) |
| `region_growing_delta` | a Python `int` or `float` ≥ 0 | scribble expansion tolerance, in windowed 0-255 units |

### Configuration

```python
IMVSConfig(device=None, max_propagation_slices=25)
```

| Option | Values | Default |
|---|---|---|
| `device` | `"cpu"`, `"cuda"` or `None` | `None`: CUDA when PyTorch can see a GPU, otherwise CPU |
| `max_propagation_slices` | an `int` ≥ 1 | `25`: the most slices `propagate` accepts in one call, the first slice included |

Apple Silicon GPUs (MPS) are not supported yet; Macs run on the CPU.

### Offline use and containers

The weights are cached in the standard Hugging Face cache (`~/.cache/huggingface` by default; set `HF_HOME` or
`HF_HUB_CACHE` to move it). Each `imvs` release loads one fixed version of the weights, so once they are cached they
are never downloaded again. `huggingface_hub` may still make a small request of its own; set `HF_HUB_OFFLINE=1` to
make sure nothing is sent. A read-only cache works too.

To keep the weights across container restarts, point the cache at a persistent folder or volume:

```bash
export HF_HOME=/path/to/persistent/folder
export HF_HUB_OFFLINE=1  # optional: no network at all; fail at once if the weights are missing
```

Without `HF_HUB_OFFLINE=1`, missing weights and no network mean retrying for 20 s or more (several minutes if a
firewall drops the traffic) before the error.

**Upgrading from 0.1.0:** 0.2.0 uses a new version of the weights. Caches prepared for 0.1.0 (baked into an image, or
used offline) need refreshing once while online; that downloads about 60 MB, since the slice mask adaptor's weights
are reused.

### Errors

| Error | Raised when |
|---|---|
| `IMVSInputError` (a `ValueError`) | an input has the wrong shape, dtype or value, or a stack is longer than `max_propagation_slices` |
| `IMVSWindowNotSetError` (a `RuntimeError`) | a method is called before `set_window` |
| `IMVSConfigError` (a `ValueError`) | by `IMVS(...)`: `device` is not `"cpu"`, `"cuda"` or `None`, or is `"cuda"` without a GPU; or `max_propagation_slices` is not an `int` ≥ 1 |
| `IMVSWeightsNotFoundError` (a `RuntimeError`) | by `IMVS(...)`: the weights aren't cached and can't be downloaded (no network, or `HF_HUB_OFFLINE=1`) |

Other download problems, such as a cache folder that can't be written, raise the underlying `huggingface_hub` or OS
error.

### What 0.3.0 returns

- `segment`: the model's prediction for the slice.
- `interactive_segment`: expands the scribbles, fine-tunes the model on the corrected mask (test-time adaptation)
  and returns the new prediction. The adapted model is kept, so later `segment` calls use it. The result is the
  model's prediction, so scribbled pixels are not guaranteed to be inside or outside it. A call runs up to 100
  fine-tuning steps: about 20 s on a fast CPU, longer on smaller machines.
- `propagate`: carries the first slice's mask through the following slices of the stack (forward only), using a
  frozen video object segmentation model ([AOT](https://github.com/yoxu515/aot-benchmark)). Slice 0 is returned
  unchanged; an empty first mask gives empty masks. It doesn't change the adapted model. On a fast CPU it takes about
  0.3 s per 512×512 slice for short stacks, more for long stacks and larger slices.
  - **At most `max_propagation_slices` slices per call (25 by default):** the tracker's memory grows with every slice
    (about 2 GB for 20 slices of 512×512, 11 GB for 100), so longer stacks raise `IMVSInputError`. Propagate long
    volumes in chunks, starting each chunk from the previous chunk's last mask. Raising the limit is possible but
    costs memory.
  - **Backwards:** pass the stack reversed, and reverse the result:
    `imvs.propagate(volume[20:41][::-1], mask_40)[::-1]`.
- `interactive_segment_and_propagate`: `interactive_segment` on the first slice, then `propagate` from that mask.
- `interactive_segment_with_propagate_custom_target`: like `interactive_segment_and_propagate`, but you pass the
  target mask for the first slice instead of scribbles. The model is adapted towards it in the same way, then the
  result is propagated. A flipped or transposed target is not detected unless its shape differs from the slice's, so
  take the target and the slices from the same voxel grid.

Each `IMVS` instance keeps its own adapted model. Use a new instance per volume.

### Known issues

- `propagate` raises a PyTorch `ValueError` for a flipped `first_slice_mask` (for example `np.fliplr(mask)` or
  `mask[::-1]`), and warns for a read-only one. Pass a copy instead: `np.array(mask)`.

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

`propagate` uses AOT; if you use it, please also cite:

```bibtex
@inproceedings{yang2021aot,
  title     = {Associating Objects with Transformers for Video Object Segmentation},
  author    = {Yang, Zongxin and Wei, Yunchao and Yang, Yi},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2021}
}
```

## License

- **Code:** Apache-2.0. Includes code adapted from [AOT](https://github.com/yoxu515/aot-benchmark) (BSD-3-Clause);
  its notice is in `THIRD_PARTY_NOTICES`, shipped with the package.
- **Model weights:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only,
  with attribution and share-alike. They are downloaded separately from
  [Hugging Face](https://huggingface.co/AbhilakshSinghReen/imvs), not shipped in this package. `imvs` needs them to
  run, so their terms apply whenever you use it.
