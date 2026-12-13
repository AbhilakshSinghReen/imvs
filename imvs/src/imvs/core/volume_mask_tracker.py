import numpy as np
import torch
from torch.nn.functional import interpolate

from imvs.core.aot.checkpoint import load_checkpoint
from imvs.core.aot.config import AOTConfig
from imvs.core.aot.engine import AOTEngine
from imvs.core.aot.model import AOT
from imvs.core.aot.preprocess import image_to_tensor
from imvs.core.device import get_device
from imvs.core.weights import get_volume_mask_tracker_weights_path
from imvs.error_handling.errors import IMVSConfigError, VolumeMaskTrackerInputError


class VolumeMaskTracker:
    def __init__(self, config):
        self.config = config
        self.aot_config = AOTConfig()
        self.device = get_device(config.device)
        self.max_propagation_slices = self.get_max_propagation_slices(config.max_propagation_slices)

        # eval mode is safe here, unlike the sma: the aot encoder uses frozen batchnorm and the model has no dropout,
        # so eval only switches off autograd bookkeeping; the propagator is never trained
        model = AOT(self.aot_config)
        self.model = load_checkpoint(model, get_volume_mask_tracker_weights_path(), self.device).eval()
        self.engine = AOTEngine(self.model, self.aot_config.long_term_mem_gap)

    def get_max_propagation_slices(self, max_propagation_slices):
        if isinstance(max_propagation_slices, bool) or not isinstance(max_propagation_slices, int):
            raise IMVSConfigError(
                f"max_propagation_slices must be an int, got {type(max_propagation_slices).__name__}"
            )
        if max_propagation_slices < 1:
            raise IMVSConfigError(f"max_propagation_slices must be >= 1, got {max_propagation_slices}")
        return max_propagation_slices

    def validate_slice_nd_arr(self, slice_nd_arr):
        # slice_nd_arr: (num_slices, rows, cols), single channel, windowed to uint8
        if slice_nd_arr.ndim != 3:
            raise VolumeMaskTrackerInputError(
                f"slice_nd_arr must be 3D (num_slices, rows, cols), got shape {slice_nd_arr.shape}"
            )
        if slice_nd_arr.shape[0] < 1:
            raise VolumeMaskTrackerInputError("slice_nd_arr must contain at least one slice")
        if slice_nd_arr.shape[0] > self.max_propagation_slices:
            raise VolumeMaskTrackerInputError(
                f"slice_nd_arr has {slice_nd_arr.shape[0]} slices, more than max_propagation_slices "
                f"({self.max_propagation_slices}); propagate in chunks, starting each chunk from the previous chunk's "
                f"last mask"
            )
        if slice_nd_arr.dtype != np.uint8:
            raise VolumeMaskTrackerInputError(f"slice_nd_arr must be windowed to uint8, got {slice_nd_arr.dtype}")

    def validate_first_slice_mask(self, slice_nd_arr, first_slice_mask):
        # first_slice_mask: (rows, cols) uint8 0/1, the mask for slice_nd_arr[0]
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

    def preprocess_slice(self, slice):
        # (rows, cols) uint8 -> (1, 3, network rows, network cols); 512 becomes 513 (stride 16 snapping, see aot docs)
        preprocessed_slice = image_to_tensor(
            slice, self.aot_config.max_long_edge, self.aot_config.stride, self.aot_config.align_corners
        )
        preprocessed_slice = preprocessed_slice.to(self.device, torch.float32)
        return preprocessed_slice

    def preprocess_mask(self, mask, network_size):
        # (rows, cols) 0/1 -> (1, 1, network rows, network cols) float, nearest resize
        mask_tensor = torch.from_numpy(mask).to(self.device, torch.float32)[None, None]
        preprocessed_mask = interpolate(mask_tensor, size=network_size, mode="nearest")
        return preprocessed_mask

    def propagate(self, slice_nd_arr, first_slice_mask):
        # forward only: slice_nd_arr[0] is the slice first_slice_mask belongs to, and is returned unchanged
        self.validate_inputs(slice_nd_arr, first_slice_mask)

        num_slices = slice_nd_arr.shape[0]
        output_shape = slice_nd_arr.shape[1:]

        # nothing to track: an empty first mask means the structure is absent, so every slice is empty
        if num_slices == 1 or not first_slice_mask.any():
            mask_nd_arr = np.zeros(slice_nd_arr.shape, dtype=np.uint8)
            mask_nd_arr[0] = first_slice_mask
            return mask_nd_arr

        mask_nd_arr = np.empty(slice_nd_arr.shape, dtype=np.uint8)
        mask_nd_arr[0] = first_slice_mask

        self.engine.reset()
        with torch.no_grad():
            first_preprocessed_slice = self.preprocess_slice(slice_nd_arr[0])
            first_preprocessed_mask = self.preprocess_mask(first_slice_mask, first_preprocessed_slice.shape[2:])
            self.engine.add_reference(first_preprocessed_slice, first_preprocessed_mask)

            for slice_index in range(1, num_slices):
                self.engine.propagate(self.preprocess_slice(slice_nd_arr[slice_index]))
                logits = self.engine.decode(output_shape)
                # softmax before argmax matches the original aot exactly, including ties
                predicted_mask = torch.argmax(torch.softmax(logits, dim=1), dim=1, keepdim=True).float()
                self.engine.update_memory(interpolate(predicted_mask, size=self.engine.input_size_2d, mode="nearest"))
                mask_nd_arr[slice_index] = predicted_mask[0, 0].cpu().numpy().astype(np.uint8)

        return mask_nd_arr
