from imvs.core.slice_mask_adaptor import SliceMaskAdaptor
from imvs.core.volume_mask_tracker import VolumeMaskTracker
from imvs.error_handling.errors import IMVSWindowNotSetError
from imvs.utils.windowing import apply_window


class IMVS:
    def __init__(self, config):
        self.slice_mask_adaptor = SliceMaskAdaptor(config)
        self.volume_mask_tracker = VolumeMaskTracker(config)

        self.window_level = None
        self.window_width = None

    def set_window(self, window_level, window_width):
        self.window_level = window_level
        self.window_width = window_width

    def window(self, slice):
        if self.window_level is None or self.window_width is None:
            raise IMVSWindowNotSetError("no window set, call set_window before segmenting")

        windowed_slice = apply_window(slice, self.window_level, self.window_width)
        return windowed_slice

    def segment(self, slice):
        windowed_slice = self.window(slice)
        mask = self.slice_mask_adaptor.segment(windowed_slice)
        return mask

    def interactive_segment(self, slice, scribbles, region_growing_delta):
        windowed_slice = self.window(slice)
        mask = self.slice_mask_adaptor.interactive_segment(windowed_slice, scribbles, region_growing_delta)
        return mask

    def propagate(self, slice_nd_arr, first_slice_mask):
        windowed_slice_nd_arr = self.window(slice_nd_arr)
        mask_nd_arr = self.volume_mask_tracker.propagate(windowed_slice_nd_arr, first_slice_mask)
        return mask_nd_arr

    def interactive_segment_and_propagate(self, slice_nd_arr, scribbles, region_growing_delta):
        windowed_slice_nd_arr = self.window(slice_nd_arr)

        self.volume_mask_tracker.validate_slice_nd_arr(windowed_slice_nd_arr)

        first_slice_mask = self.slice_mask_adaptor.interactive_segment(
            windowed_slice_nd_arr[0], scribbles, region_growing_delta
        )
        mask_nd_arr = self.volume_mask_tracker.propagate(windowed_slice_nd_arr, first_slice_mask)
        return mask_nd_arr

    def interactive_segment_with_propagate_custom_target(self, slice_nd_arr, target_mask):
        # like interactive_segment_and_propagate, but the caller supplies the target mask for slice_nd_arr[0]
        windowed_slice_nd_arr = self.window(slice_nd_arr)

        self.volume_mask_tracker.validate_slice_nd_arr(windowed_slice_nd_arr)

        first_slice_mask = self.slice_mask_adaptor.interactive_segment_with_custom_target(
            windowed_slice_nd_arr[0], target_mask
        )
        mask_nd_arr = self.volume_mask_tracker.propagate(windowed_slice_nd_arr, first_slice_mask)
        return mask_nd_arr
