import warnings

import numpy as np

from imvs.error_handling.errors import VolumeMaskTrackerInputError


class VolumeMaskTracker:
    def __init__(self, config):
        self.config = config

    def validate_slice_nd_arr(self, slice_nd_arr):
        if slice_nd_arr.ndim != 3:
            raise VolumeMaskTrackerInputError(
                f"slice_nd_arr must be 3D (num_slices, rows, cols), got shape {slice_nd_arr.shape}"
            )
        if slice_nd_arr.shape[0] < 1:
            raise VolumeMaskTrackerInputError("slice_nd_arr must contain at least one slice")
        if slice_nd_arr.dtype != np.uint8:
            raise VolumeMaskTrackerInputError(f"slice_nd_arr must be windowed to uint8, got {slice_nd_arr.dtype}")

    def validate_first_slice_mask(self, slice_nd_arr, first_slice_mask):
        if first_slice_mask.shape != slice_nd_arr.shape[1:]:
            raise VolumeMaskTrackerInputError(
                f"first_slice_mask must have shape {slice_nd_arr.shape[1:]}, got {first_slice_mask.shape}"
            )
        if first_slice_mask.dtype != np.uint8:
            raise VolumeMaskTrackerInputError(f"first_slice_mask must be uint8, got {first_slice_mask.dtype}")
        if not np.isin(first_slice_mask, (0, 1)).all():
            raise VolumeMaskTrackerInputError(
                f"first_slice_mask must contain only 0 and 1, got values {np.unique(first_slice_mask)[:10]}"
            )

    def validate_inputs(self, slice_nd_arr, first_slice_mask):
        self.validate_slice_nd_arr(slice_nd_arr)
        self.validate_first_slice_mask(slice_nd_arr, first_slice_mask)

    def propagate(self, slice_nd_arr, first_slice_mask):
        self.validate_inputs(slice_nd_arr, first_slice_mask)

        warnings.warn(
            "propagate is a placeholder in imvs 0.1.0: it repeats the first slice's mask on every slice",
            stacklevel=3,
        )

        num_slices = slice_nd_arr.shape[0]
        mask_nd_arr = np.repeat(first_slice_mask[np.newaxis], num_slices, axis=0)
        return mask_nd_arr
