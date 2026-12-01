from importlib.metadata import version

from imvs.config import IMVSConfig
from imvs.error_handling.errors import (
    IMVSInputError,
    IMVSWindowNotSetError,
    SliceMaskAdaptorInputError,
    VolumeMaskTrackerInputError,
)
from imvs.imvs import IMVS


__version__ = version("imvs")
