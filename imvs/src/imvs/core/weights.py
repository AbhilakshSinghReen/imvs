from huggingface_hub import hf_hub_download
from huggingface_hub.utils import LocalEntryNotFoundError

from imvs.error_handling.errors import IMVSWeightsNotFoundError


WEIGHTS_REPO_ID = "AbhilakshSinghReen/imvs"
WEIGHTS_REVISION = "636d35febdcd9e505ef720d113796800c15df736"
SMA_WEIGHTS_FILE_NAME = "sma/unet_plus_plus.safetensors"


def get_sma_weights_path():
    # downloaded from hugging face on first use, then served from the hugging face cache (HF_HOME / HF_HUB_CACHE)
    try:
        weights_path = hf_hub_download(
            WEIGHTS_REPO_ID,
            SMA_WEIGHTS_FILE_NAME,
            revision=WEIGHTS_REVISION,
        )
    except LocalEntryNotFoundError as error:
        raise IMVSWeightsNotFoundError(
            f"could not download the IMVS weights from https://huggingface.co/{WEIGHTS_REPO_ID} and they are not in "
            f"the local cache. Connect to the internet once so they can be downloaded and cached."
        ) from error
    
    return weights_path
