import numpy as np

from imvs.error_handling.errors import SliceMaskAdaptorInputError


class SliceMaskAdaptor:
    def __init__(self, config):
        self.config = config
        self.rng = np.random.default_rng()
        
        self.current_mask = None

    def validate_slice(self, slice):
        
        if slice.ndim != 2:
            raise SliceMaskAdaptorInputError(f"slice must be 2D (rows, cols), got shape {slice.shape}")
        if slice.dtype != np.uint8:
            raise SliceMaskAdaptorInputError(f"slice must be windowed to uint8, got {slice.dtype}")

    def validate_slice_and_scribbles(self, slice, scribbles):
        
        self.validate_slice(slice)

        expected_scribbles_shape = (2, *slice.shape)
        if scribbles.shape != expected_scribbles_shape:
            raise SliceMaskAdaptorInputError(
                f"scribbles must have shape {expected_scribbles_shape} (fg/bg, rows, cols), got {scribbles.shape}"
            )
        if scribbles.dtype != np.uint8:
            raise SliceMaskAdaptorInputError(f"scribbles must be uint8, got {scribbles.dtype}")

    def validate_region_growing_delta(self, region_growing_delta):
        
        if isinstance(region_growing_delta, bool) or not isinstance(region_growing_delta, (int, float)):
            raise SliceMaskAdaptorInputError(
                f"region_growing_delta must be a number, got {type(region_growing_delta).__name__}"
            )
        if region_growing_delta < 0:
            raise SliceMaskAdaptorInputError(f"region_growing_delta must be >= 0, got {region_growing_delta}")

    def build_placeholder_mask(self, slice_shape):
        
        rows, cols = slice_shape
        center_row = self.rng.uniform(0.3, 0.7) * rows
        center_col = self.rng.uniform(0.3, 0.7) * cols
        radius_row = self.rng.uniform(0.1, 0.25) * rows
        radius_col = self.rng.uniform(0.1, 0.25) * cols

        row_indices, col_indices = np.ogrid[:rows, :cols]
        ellipse = ((row_indices - center_row) / radius_row) ** 2 + ((col_indices - center_col) / radius_col) ** 2 <= 1
        placeholder_mask = ellipse.astype(np.uint8)
        return placeholder_mask

    def get_current_mask(self, slice_shape):
        
        if self.current_mask is None or self.current_mask.shape != slice_shape:
            self.current_mask = self.build_placeholder_mask(slice_shape)
        return self.current_mask

    def segment(self, slice):
        self.validate_slice(slice)

        mask = self.get_current_mask(slice.shape).copy()
        return mask

    def interactive_segment(self, slice, scribbles, region_growing_delta):
        self.validate_slice_and_scribbles(slice, scribbles)
        self.validate_region_growing_delta(region_growing_delta)

        current_mask = self.get_current_mask(slice.shape)
        updated_mask = ((current_mask > 0) | (scribbles[0] > 0)) & (scribbles[1] == 0)
        self.current_mask = updated_mask.astype(np.uint8)

        mask = self.current_mask.copy()
        return mask
