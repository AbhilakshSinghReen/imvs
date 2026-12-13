from huggingface_hub import hf_hub_download
from huggingface_hub.utils import LocalEntryNotFoundError

from imvs.error_handling.errors import IMVSWeightsNotFoundError


WEIGHTS_REPO_ID = "AbhilakshSinghReen/imvs"
WEIGHTS_REVISION = "10c2eae54304fc5960719b2fb31f337bba843964"
SLICE_MASK_ADAPTOR_WEIGHTS_FILE_NAME = "slice-mask-adaptor/unet_plus_plus.safetensors"
VOLUME_MASK_TRACKER_WEIGHTS_FILE_NAME = "volume-mask-tracker/aot.safetensors"


def get_weights_path(weights_file_name):
    # downloaded from hugging face on first use, then served from the hugging face cache (HF_HOME / HF_HUB_CACHE)
    try:
        weights_path = hf_hub_download(
            WEIGHTS_REPO_ID,
            weights_file_name,
            revision=WEIGHTS_REVISION,
        )
    except LocalEntryNotFoundError as error:
        raise IMVSWeightsNotFoundError(
            f"could not download the IMVS weights from https://huggingface.co/{WEIGHTS_REPO_ID} and they are not in "
            f"the local cache. Connect to the internet once so they can be downloaded and cached."
        ) from error

    return weights_path


def get_slice_mask_adaptor_weights_path():
    slice_mask_adaptor_weights_path = get_weights_path(SLICE_MASK_ADAPTOR_WEIGHTS_FILE_NAME)
    return slice_mask_adaptor_weights_path


def get_volume_mask_tracker_weights_path():
    volume_mask_tracker_weights_path = get_weights_path(VOLUME_MASK_TRACKER_WEIGHTS_FILE_NAME)
    return volume_mask_tracker_weights_path
