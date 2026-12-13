import torch

from imvs.error_handling.errors import IMVSConfigError


SUPPORTED_DEVICES = ("cpu", "cuda")


def get_device(device_name):
    # device_name: "cpu", "cuda", or None to use cuda when torch can see it, else cpu
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    if device_name not in SUPPORTED_DEVICES:
        raise IMVSConfigError(f"device must be one of {SUPPORTED_DEVICES} or None, got {device_name!r}")

    if device_name == "cuda" and not torch.cuda.is_available():
        raise IMVSConfigError("device is 'cuda', but torch cannot see a CUDA device")

    device = torch.device(device_name)
    return device
