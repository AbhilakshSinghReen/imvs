class IMVSWindowNotSetError(RuntimeError):
    pass


class IMVSInputError(ValueError):
    pass


class SliceMaskAdaptorInputError(IMVSInputError):
    pass


class VolumeMaskTrackerInputError(IMVSInputError):
    pass
