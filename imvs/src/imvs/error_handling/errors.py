class IMVSWindowNotSetError(RuntimeError):
    pass


class IMVSInputError(ValueError):
    pass


class IMVSConfigError(ValueError):
    pass


class IMVSWeightsNotFoundError(RuntimeError):
    pass


class SliceMaskAdaptorInputError(IMVSInputError):
    pass


class VolumeMaskTrackerInputError(IMVSInputError):
    pass
