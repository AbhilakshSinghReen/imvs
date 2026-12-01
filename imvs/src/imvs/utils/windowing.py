import numpy as np


WINDOWED_DTYPE = np.uint8
WINDOWED_MAX_VALUE = np.iinfo(WINDOWED_DTYPE).max


def apply_window(voxels_nd_arr, window_level, window_width):
    window_lower_bound = window_level - (window_width / 2)

    scaled_voxels_nd_arr = (voxels_nd_arr.astype(np.float32) - window_lower_bound) \
        * (WINDOWED_MAX_VALUE / window_width)
    
    windowed_voxels_nd_arr = np.clip(
        np.rint(scaled_voxels_nd_arr),
        0,
        WINDOWED_MAX_VALUE
    ).astype(WINDOWED_DTYPE)

    return windowed_voxels_nd_arr
