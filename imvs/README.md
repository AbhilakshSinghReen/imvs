# imvs

**IMVS: Interactive Medical Volume Segmentation with Test-Time Adaptation**

> **Pre-alpha (0.0.1): placeholder outputs, no models.**
> This release has the public API only: the `IMVS` class, input validation and windowing.
> The masks it returns are placeholders, not model predictions. The models, with weights on
> Hugging Face, come in a later release.
>
> **Research use only. Not a medical device.**

[Paper (arXiv:2609.16775)](https://arxiv.org/abs/2609.16775) · [Source](https://github.com/AbhilakshSinghReen/imvs) · [Issues](https://github.com/AbhilakshSinghReen/imvs/issues)

## Install

```bash
pip install imvs
```

Requires Python 3.12 or newer. The only dependency is `numpy`.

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

# or both in one call
mask_nd_arr = imvs.interactive_segment_and_propagate(volume[40:60], scribbles, region_growing_delta=20.0)
```

All masks are `uint8` arrays with values 0 and 1, the same rows and cols as the input.

### Inputs

| Argument | Shape | Notes |
|---|---|---|
| `slice` | `(rows, cols)` | raw intensities; windowed with the window from `set_window` |
| `slice_nd_arr` | `(num_slices, rows, cols)` | slice 0 is the one the mask belongs to |
| `scribbles` | `(2, rows, cols)`, `uint8` | channel 0 foreground, channel 1 background |
| `first_slice_mask` | `(rows, cols)`, `uint8`, 0/1 | the mask for `slice_nd_arr[0]` |
| `region_growing_delta` | number ≥ 0 | scribble expansion tolerance, in windowed 0-255 units |

Invalid input raises `IMVSInputError`, a `ValueError`. Calling a method before `set_window` raises `IMVSWindowNotSetError`.

### What 0.0.1 actually returns

- `segment`: a random blob on the first call, then the last saved mask.
- `interactive_segment`: the saved mask with foreground scribbles added and background scribbles removed. The result is saved, so the next `segment` returns it.
- `propagate`: the first slice's mask, repeated on every slice.

Each `IMVS` instance keeps its own state. Use a new instance per volume.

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

Code: Apache-2.0. Model weights, when released, will be licensed separately for non-commercial research use.
