import copy

import cv2
import numpy as np
import torch
from torch.nn import BCELoss
from torch.nn.functional import interpolate
from torch.optim import Adam as AdamOptimizer
from torchvision import transforms

from imvs.core.device import get_device
from imvs.core.unet_plus_plus import load_unet_plus_plus
from imvs.core.weights import get_slice_mask_adaptor_weights_path
from imvs.error_handling.errors import SliceMaskAdaptorInputError


UNET_PLUS_PLUS_PARAMS = {
    "encoder_name": "resnet34",
    "encoder_depth": 4,
    "decoder_channels": (256, 128, 64, 32),
    "in_channels": 1,
    "classes": 1,
}
ADAPTATION_PARAMS = {
    "break_constraint_error": 0.0001,
    "learning_rate": 0.01,
    "max_iterations": 100,
    "weight_decay": 0.0001,
}

MODEL_INPUT_DIMENSIONS = (256, 256)
PREDICTION_THRESHOLD = 0.5
# smoothing before region growing, so pixel noise inside a structure does not break connectivity
SCRIBBLE_EXPANSION_SMOOTHING_KERNEL_SIZE = (5, 5)


class SliceMaskAdaptor:
    def __init__(self, config):
        self.config = config
        self.adaptation_params = ADAPTATION_PARAMS
        self.device = get_device(config.device)

        # the model is deliberately left in train mode, do not call model.eval():
        # batchnorm must normalize with each slice's own statistics; the stored running averages give much worse
        # masks (liver slice 40 dice 0.61 -> 0.33), and interactive_segment adapts in train mode too
        self.model = load_unet_plus_plus(get_slice_mask_adaptor_weights_path(), UNET_PLUS_PLUS_PARAMS, self.device)

        self.loss_criterion = BCELoss()
        self.image_preprocessing_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Resize(size=MODEL_INPUT_DIMENSIONS),
        ])
    
    def validate_slice(self, slice):
        # slice: (rows, cols), single channel, windowed to uint8
        if slice.ndim != 2:
            raise SliceMaskAdaptorInputError(f"slice must be 2D (rows, cols), got shape {slice.shape}")
        if slice.dtype != np.uint8:
            raise SliceMaskAdaptorInputError(f"slice must be windowed to uint8, got {slice.dtype}")

    def validate_slice_and_scribbles(self, slice, scribbles):
        # scribbles: (2, rows, cols), channel 0 is foreground, channel 1 is background
        self.validate_slice(slice)

        expected_scribbles_shape = (2, *slice.shape)
        if scribbles.shape != expected_scribbles_shape:
            raise SliceMaskAdaptorInputError(
                f"scribbles must have shape {expected_scribbles_shape} (fg/bg, rows, cols), got {scribbles.shape}"
            )
        if scribbles.dtype != np.uint8:
            raise SliceMaskAdaptorInputError(f"scribbles must be uint8, got {scribbles.dtype}")

    def validate_region_growing_delta(self, region_growing_delta):
        # region_growing_delta: intensity tolerance in windowed (0-255) units
        if isinstance(region_growing_delta, bool) or not isinstance(region_growing_delta, (int, float)):
            raise SliceMaskAdaptorInputError(
                f"region_growing_delta must be a number, got {type(region_growing_delta).__name__}"
            )
        if region_growing_delta < 0:
            raise SliceMaskAdaptorInputError(f"region_growing_delta must be >= 0, got {region_growing_delta}")

    def validate_target_mask(self, slice, target_mask):
        # target_mask: (rows, cols) uint8 0/1, the mask the model is adapted towards for this slice
        if target_mask.shape != slice.shape:
            raise SliceMaskAdaptorInputError(
                f"target_mask must have the slice's shape {slice.shape}, got {target_mask.shape}"
            )
        if target_mask.dtype != np.uint8:
            raise SliceMaskAdaptorInputError(f"target_mask must be uint8, got {target_mask.dtype}")
        if not np.isin(target_mask, (0, 1)).all():
            raise SliceMaskAdaptorInputError(
                f"target_mask must contain only 0 and 1, got values {np.unique(target_mask)[:10]}"
            )

    def preprocess_slice(self, slice):
        transformed_slice = self.image_preprocessing_transform(slice)
        return transformed_slice.unsqueeze(0).to(self.device, torch.float32)

    def preprocess_mask(self, mask):
        resized_mask = cv2.resize(mask, MODEL_INPUT_DIMENSIONS)
        mask_tensor = torch.from_numpy(resized_mask > 0)
        return mask_tensor.unsqueeze(0).unsqueeze(0).to(self.device, torch.float32)

    def postprocess_mask(self, mask_probabilities, output_shape):
        thresholded_mask = mask_probabilities[0][0].ge(PREDICTION_THRESHOLD)
        resized_mask = interpolate(
            thresholded_mask.unsqueeze(0).unsqueeze(0).float(),
            size=output_shape,
            mode="nearest",
        )
        return resized_mask.bool().squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)

    def grow_region(self, smoothed_slice, seed_mask, blocked_mask, region_growing_delta):
        # connected pixels within region_growing_delta of the seed's mean intensity, never entering blocked_mask
        if not seed_mask.any():
            grown_mask = np.zeros_like(seed_mask, dtype=bool)
            return grown_mask

        seed_mean_intensity = float(smoothed_slice[seed_mask].mean())
        similar_mask = (np.abs(smoothed_slice - seed_mean_intensity) <= region_growing_delta) & ~blocked_mask
        similar_mask |= seed_mask

        _, component_labels = cv2.connectedComponents(similar_mask.astype(np.uint8), connectivity=8)
        grown_mask = np.isin(component_labels, np.unique(component_labels[seed_mask]))
        return grown_mask

    def expand_scribbles(self, slice, scribbles, region_growing_delta):
        # grows fg and bg scribbles separately into similar-looking connected pixels
        # each may not grow into the other's scribbles; pixels both reach are dropped from both
        smoothed_slice = cv2.GaussianBlur(slice, SCRIBBLE_EXPANSION_SMOOTHING_KERNEL_SIZE, 0).astype(np.float32)
        foreground_scribbles = scribbles[0] > 0
        background_scribbles = scribbles[1] > 0

        expanded_foreground = self.grow_region(
            smoothed_slice, foreground_scribbles, background_scribbles, region_growing_delta
        )
        expanded_background = self.grow_region(
            smoothed_slice, background_scribbles, foreground_scribbles, region_growing_delta
        )
        contested_mask = expanded_foreground & expanded_background

        expanded_scribbles = np.stack([
            expanded_foreground & ~contested_mask,
            expanded_background & ~contested_mask,
        ]).astype(np.uint8)
        return expanded_scribbles

    def build_target_mask(self, slice, expanded_scribbles):
        # base is the current prediction; expanded fg scribbles add pixels, expanded bg scribbles remove them
        base_mask = self.segment(slice)
        expanded_foreground, expanded_background = expanded_scribbles

        target_mask = ((base_mask > 0) | (expanded_foreground > 0)) & (expanded_background == 0)
        target_mask = target_mask.astype(np.uint8)
        return target_mask

    def segment(self, slice):
        self.validate_slice(slice)

        preprocessed_slice = self.preprocess_slice(slice)
        with torch.no_grad():
            mask_probabilities = torch.sigmoid(self.model.forward(preprocessed_slice))
        return self.postprocess_mask(mask_probabilities, slice.shape[:2])

    def interactive_segment(self, slice, scribbles, region_growing_delta):
        self.validate_slice_and_scribbles(slice, scribbles)
        self.validate_region_growing_delta(region_growing_delta)

        expanded_scribbles = self.expand_scribbles(slice, scribbles, region_growing_delta)
        target_mask = self.build_target_mask(slice, expanded_scribbles)

        mask = self.adapt_to_target_mask(slice, target_mask)
        return mask

    def interactive_segment_with_custom_target(self, slice, target_mask):
        # like interactive_segment, but the caller supplies the target mask instead of scribbles
        self.validate_slice(slice)
        self.validate_target_mask(slice, target_mask)

        mask = self.adapt_to_target_mask(slice, target_mask)
        return mask

    def adapt_to_target_mask(self, slice, target_mask):
        # fine-tunes a copy of the model towards target_mask, keeps the lowest-loss weights, returns their mask
        preprocessed_slice = self.preprocess_slice(slice)
        preprocessed_target_mask = self.preprocess_mask(target_mask)

        adapted_model = copy.deepcopy(self.model)
        optimizer = AdamOptimizer(
            adapted_model.parameters(),
            lr=self.adaptation_params["learning_rate"],
            weight_decay=self.adaptation_params["weight_decay"],
        )

        current_iteration = 0
        constraint_error_value = float("inf")
        best_loss = float("inf")
        best_mask_probabilities = None
        best_model_state = None

        while (
            constraint_error_value > self.adaptation_params["break_constraint_error"]
            and current_iteration < self.adaptation_params["max_iterations"]
        ):
            optimizer.zero_grad()

            mask_probabilities = torch.sigmoid(adapted_model.forward(preprocessed_slice))
            constraint_error = self.loss_criterion(mask_probabilities, preprocessed_target_mask)

            constraint_error.backward()

            # the mask comes from the weights before this step, so they are saved before stepping; keeping the
            # weights of the returned mask means the next segment() reproduces it (keeping the last weights
            # instead dropped a vessel slice from dice 0.89 to 0.17 after a late loss spike)
            constraint_error_value = constraint_error.item()
            if best_mask_probabilities is None:
                best_mask_probabilities = mask_probabilities.detach()
                best_model_state = self.copy_model_state(adapted_model)
            if best_loss > constraint_error_value and current_iteration > 0:
                best_loss = constraint_error_value
                best_mask_probabilities = mask_probabilities.detach()
                best_model_state = self.copy_model_state(adapted_model)

            optimizer.step()
            current_iteration += 1

        adapted_model.load_state_dict(best_model_state)
        self.model = adapted_model
        return self.postprocess_mask(best_mask_probabilities, slice.shape[:2])

    def copy_model_state(self, model):
        model_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        return model_state
