import numpy as np

from imvs import IMVS, IMVSConfig


WINDOW_LEVEL = 40.0
WINDOW_WIDTH = 400.0


def make_imvs():
    imvs = IMVS(IMVSConfig())
    imvs.set_window(WINDOW_LEVEL, WINDOW_WIDTH)
    return imvs


def make_slice(slice_shape):
    # raw intensities, like an unwindowed ct slice
    slice = np.random.randint(-1024, 3072, size=slice_shape).astype(np.float32)
    return slice


def make_scribbles(slice_shape):
    scribbles = np.zeros((2, *slice_shape), dtype=np.uint8)
    return scribbles
