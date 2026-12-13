# the volume mask tracker's memory grows with every slice it propagates through (about 2 GB for 20 slices of
# 512x512, 11 GB for 100), so propagate refuses longer stacks; propagate long volumes in chunks
DEFAULT_MAX_PROPAGATION_SLICES = 25


class IMVSConfig:
    # device: "cpu", "cuda", or None to use cuda when torch can see it, else cpu
    # max_propagation_slices: the most slices propagate accepts in one call, the first slice included
    def __init__(self, device=None, max_propagation_slices=DEFAULT_MAX_PROPAGATION_SLICES):
        self.device = device
        self.max_propagation_slices = max_propagation_slices
