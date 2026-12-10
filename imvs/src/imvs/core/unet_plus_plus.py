from safetensors.torch import load_file
from segmentation_models_pytorch import UnetPlusPlus


def build_unet_plus_plus(architecture_params):
    unet_plus_plus = UnetPlusPlus(
        encoder_name=architecture_params["encoder_name"],
        encoder_depth=architecture_params["encoder_depth"],
        encoder_weights=None,
        decoder_channels=architecture_params["decoder_channels"],
        in_channels=architecture_params["in_channels"],
        classes=architecture_params["classes"],
        activation=None,
        aux_params=None,
    )
    return unet_plus_plus


def load_unet_plus_plus(weights_path, architecture_params, device):
    unet_plus_plus = build_unet_plus_plus(architecture_params)
    unet_plus_plus.load_state_dict(load_file(weights_path, device="cpu"))
    unet_plus_plus = unet_plus_plus.to(device)
    return unet_plus_plus
