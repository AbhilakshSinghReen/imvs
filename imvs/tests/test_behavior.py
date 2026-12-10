import numpy as np
import pytest
import torch

from imvs import IMVS, IMVSConfig, IMVSConfigError, IMVSWindowNotSetError
from imvs.core.slice_mask_adaptor import SliceMaskAdaptor


SLICE_SHAPE = (256, 256)
REGION_GROWING_DELTA = 20.0
# a few iterations keep the tests fast; the weights bug needs only one step after the lowest-loss iteration
MAX_ITERATIONS = 5


def make_disk_slice_and_scribbles():
    # a bright disk on a darker background, already windowed; a fg stroke inside it, a bg stroke outside
    rows, cols = np.ogrid[:SLICE_SHAPE[0], :SLICE_SHAPE[1]]
    disk = (rows - 128) ** 2 + (cols - 128) ** 2 <= 60 ** 2
    slice = np.where(disk, 200, 100).astype(np.uint8)
    scribbles = np.zeros((2, *SLICE_SHAPE), dtype=np.uint8)
    scribbles[0, 127:130, 110:150] = 1
    scribbles[1, 20:23, 20:60] = 1
    return slice, scribbles


def test_segment_requires_a_window():
    unwindowed_imvs = IMVS(IMVSConfig())

    with pytest.raises(IMVSWindowNotSetError):
        unwindowed_imvs.segment(np.zeros(SLICE_SHAPE, dtype=np.float32))


def test_segment_after_interactive_segment_reproduces_the_returned_mask():
    # interactive_segment returns its lowest-loss mask; it must also keep that iteration's weights, so the next
    # segment() (and every later slice) uses the model that produced what the user saw
    torch.manual_seed(0)
    slice_mask_adaptor = SliceMaskAdaptor(IMVSConfig())
    slice_mask_adaptor.adaptation_params = {**slice_mask_adaptor.adaptation_params, "max_iterations": MAX_ITERATIONS}
    slice, scribbles = make_disk_slice_and_scribbles()

    returned_mask = slice_mask_adaptor.interactive_segment(slice, scribbles, REGION_GROWING_DELTA)
    mask_after = slice_mask_adaptor.segment(slice)

    assert np.array_equal(mask_after, returned_mask)


def test_unknown_device_raises():
    with pytest.raises(IMVSConfigError):
        IMVS(IMVSConfig(device="tpu"))


@pytest.mark.skipif(torch.cuda.is_available(), reason="this machine has cuda")
def test_cuda_without_cuda_raises():
    with pytest.raises(IMVSConfigError):
        IMVS(IMVSConfig(device="cuda"))


def test_propagate_is_a_placeholder_that_repeats_the_first_slice_mask(imvs):
    slice_nd_arr = np.random.randint(-1024, 3072, size=(5, *SLICE_SHAPE)).astype(np.float32)
    first_slice_mask = np.zeros(SLICE_SHAPE, dtype=np.uint8)
    first_slice_mask[100:200, 50:150] = 1

    with pytest.warns(UserWarning, match="placeholder"):
        mask_nd_arr = imvs.propagate(slice_nd_arr, first_slice_mask)

    for mask in mask_nd_arr:
        assert np.array_equal(mask, first_slice_mask)


def test_interactive_segment_and_propagate_repeats_the_interactive_mask(imvs):
    # the first slice gets the real interactive_segment; the placeholder propagate repeats its mask
    slice_nd_arr = np.random.randint(-1024, 3072, size=(3, *SLICE_SHAPE)).astype(np.float32)
    scribbles = np.zeros((2, *SLICE_SHAPE), dtype=np.uint8)
    scribbles[0, 127:130, 110:150] = 1

    with pytest.warns(UserWarning, match="placeholder"):
        mask_nd_arr = imvs.interactive_segment_and_propagate(slice_nd_arr, scribbles, REGION_GROWING_DELTA)

    for mask in mask_nd_arr[1:]:
        assert np.array_equal(mask, mask_nd_arr[0])
    assert np.array_equal(imvs.segment(slice_nd_arr[0]), mask_nd_arr[0])
