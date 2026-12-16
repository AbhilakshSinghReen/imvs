import warnings

import numpy as np
import pytest
import torch

from imvs import IMVS, IMVSConfig, IMVSConfigError, IMVSWindowNotSetError, SliceMaskAdaptorInputError, VolumeMaskTrackerInputError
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


def make_moving_disk_volume(num_slices):
    # a bright disk on a darker background that drifts right by 2 px per slice, already windowed to 0-255;
    # the masks are the ground truth for each slice
    rows, cols = np.ogrid[:SLICE_SHAPE[0], :SLICE_SHAPE[1]]
    slice_nd_arr = np.empty((num_slices, *SLICE_SHAPE), dtype=np.uint8)
    mask_nd_arr = np.empty((num_slices, *SLICE_SHAPE), dtype=np.uint8)
    for slice_index in range(num_slices):
        disk = (rows - 128) ** 2 + (cols - (100 + 2 * slice_index)) ** 2 <= 40 ** 2
        slice_nd_arr[slice_index] = np.where(disk, 200, 60)
        mask_nd_arr[slice_index] = disk
    return slice_nd_arr, mask_nd_arr


def dice(first_mask, second_mask):
    overlap = int(np.count_nonzero((first_mask > 0) & (second_mask > 0)))
    total = int(np.count_nonzero(first_mask)) + int(np.count_nonzero(second_mask))
    return 2 * overlap / total


def test_propagate_tracks_a_moving_structure(imvs):
    slice_nd_arr, ground_truth_mask_nd_arr = make_moving_disk_volume(6)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mask_nd_arr = imvs.propagate(slice_nd_arr, ground_truth_mask_nd_arr[0])

    assert np.array_equal(mask_nd_arr[0], ground_truth_mask_nd_arr[0])
    for slice_index in range(1, 6):
        assert dice(mask_nd_arr[slice_index], ground_truth_mask_nd_arr[slice_index]) > 0.9


def test_propagate_is_repeatable(imvs):
    # the tracker keeps memory between slices; it must be reset so one call does not leak into the next
    slice_nd_arr, ground_truth_mask_nd_arr = make_moving_disk_volume(4)

    first_mask_nd_arr = imvs.propagate(slice_nd_arr, ground_truth_mask_nd_arr[0])
    imvs.propagate(slice_nd_arr[::-1].copy(), ground_truth_mask_nd_arr[-1])
    second_mask_nd_arr = imvs.propagate(slice_nd_arr, ground_truth_mask_nd_arr[0])

    assert np.array_equal(first_mask_nd_arr, second_mask_nd_arr)


def test_propagate_single_slice_returns_the_first_slice_mask(imvs):
    slice_nd_arr, ground_truth_mask_nd_arr = make_moving_disk_volume(1)

    mask_nd_arr = imvs.propagate(slice_nd_arr, ground_truth_mask_nd_arr[0])

    assert mask_nd_arr.shape == (1, *SLICE_SHAPE)
    assert np.array_equal(mask_nd_arr[0], ground_truth_mask_nd_arr[0])


def test_propagate_empty_first_slice_mask_gives_empty_masks(imvs):
    slice_nd_arr, _ = make_moving_disk_volume(3)

    mask_nd_arr = imvs.propagate(slice_nd_arr, np.zeros(SLICE_SHAPE, dtype=np.uint8))

    assert mask_nd_arr.shape == (3, *SLICE_SHAPE)
    assert not mask_nd_arr.any()


@pytest.mark.parametrize(
    "first_slice_mask",
    [
        np.full(SLICE_SHAPE, 255, dtype=np.uint8),
        np.ones(SLICE_SHAPE, dtype=np.float32),
        np.ones(SLICE_SHAPE, dtype=bool),
    ],
    ids=["0_255", "float32", "bool"],
)
def test_propagate_rejects_a_first_slice_mask_that_is_not_uint8_0_1(imvs, first_slice_mask):
    slice_nd_arr, _ = make_moving_disk_volume(3)

    with pytest.raises(VolumeMaskTrackerInputError):
        imvs.propagate(slice_nd_arr, first_slice_mask)


def test_interactive_segment_and_propagate_starts_from_the_interactive_mask(imvs):
    # the first slice gets interactive_segment, and propagation starts from that mask
    slice_nd_arr, _ = make_moving_disk_volume(3)
    scribbles = np.zeros((2, *SLICE_SHAPE), dtype=np.uint8)
    scribbles[0, 127:130, 90:110] = 1

    mask_nd_arr = imvs.interactive_segment_and_propagate(slice_nd_arr, scribbles, REGION_GROWING_DELTA)

    assert mask_nd_arr.shape == (3, *SLICE_SHAPE)
    assert np.array_equal(imvs.segment(slice_nd_arr[0]), mask_nd_arr[0])


def test_propagate_accepts_exactly_max_propagation_slices(imvs):
    max_propagation_slices = imvs.volume_mask_tracker.max_propagation_slices
    slice_nd_arr, ground_truth_mask_nd_arr = make_moving_disk_volume(max_propagation_slices)

    mask_nd_arr = imvs.propagate(slice_nd_arr, ground_truth_mask_nd_arr[0])

    assert mask_nd_arr.shape == (max_propagation_slices, *SLICE_SHAPE)


def test_propagate_rejects_more_than_max_propagation_slices(imvs):
    max_propagation_slices = imvs.volume_mask_tracker.max_propagation_slices
    slice_nd_arr, ground_truth_mask_nd_arr = make_moving_disk_volume(max_propagation_slices + 1)

    with pytest.raises(VolumeMaskTrackerInputError, match="max_propagation_slices"):
        imvs.propagate(slice_nd_arr, ground_truth_mask_nd_arr[0])


def test_interactive_segment_and_propagate_rejects_a_long_stack_before_adapting(imvs):
    # the stack is checked first, so a too-long stack fails at once instead of after interactive_segment
    max_propagation_slices = imvs.volume_mask_tracker.max_propagation_slices
    slice_nd_arr, _ = make_moving_disk_volume(max_propagation_slices + 1)
    scribbles = np.zeros((2, *SLICE_SHAPE), dtype=np.uint8)
    scribbles[0, 127:130, 90:110] = 1
    mask_before = imvs.segment(slice_nd_arr[0])

    with pytest.raises(VolumeMaskTrackerInputError, match="max_propagation_slices"):
        imvs.interactive_segment_and_propagate(slice_nd_arr, scribbles, REGION_GROWING_DELTA)

    assert np.array_equal(imvs.segment(slice_nd_arr[0]), mask_before)


def test_max_propagation_slices_can_be_configured():
    imvs = IMVS(IMVSConfig(max_propagation_slices=3))
    imvs.set_window(127.5, 255.0)
    slice_nd_arr, ground_truth_mask_nd_arr = make_moving_disk_volume(4)

    assert imvs.propagate(slice_nd_arr[:3], ground_truth_mask_nd_arr[0]).shape == (3, *SLICE_SHAPE)
    with pytest.raises(VolumeMaskTrackerInputError):
        imvs.propagate(slice_nd_arr, ground_truth_mask_nd_arr[0])


@pytest.mark.parametrize("max_propagation_slices", [0, -1, 2.5, "25", True], ids=["zero", "negative", "float", "str", "bool"])
def test_invalid_max_propagation_slices_raises(max_propagation_slices):
    with pytest.raises(IMVSConfigError):
        IMVS(IMVSConfig(max_propagation_slices=max_propagation_slices))


def test_custom_target_matches_interactive_segment_given_the_same_target():
    # interactive_segment is target building + adaptation; feeding its target to the custom-target method must give
    # the same mask and the same adapted weights
    slice, scribbles = make_disk_slice_and_scribbles()
    torch.manual_seed(0)
    scribble_adaptor = SliceMaskAdaptor(IMVSConfig())
    scribble_adaptor.adaptation_params = {**scribble_adaptor.adaptation_params, "max_iterations": MAX_ITERATIONS}
    target_mask = scribble_adaptor.build_target_mask(
        slice, scribble_adaptor.expand_scribbles(slice, scribbles, REGION_GROWING_DELTA)
    )
    torch.manual_seed(0)
    custom_adaptor = SliceMaskAdaptor(IMVSConfig())
    custom_adaptor.adaptation_params = {**custom_adaptor.adaptation_params, "max_iterations": MAX_ITERATIONS}

    scribble_mask = scribble_adaptor.interactive_segment(slice, scribbles, REGION_GROWING_DELTA)
    custom_mask = custom_adaptor.interactive_segment_with_custom_target(slice, target_mask)

    assert np.array_equal(custom_mask, scribble_mask)
    assert np.array_equal(custom_adaptor.segment(slice), scribble_adaptor.segment(slice))


def test_custom_target_adapts_towards_the_target():
    # the model, adapted on a disk target, should predict roughly that disk
    slice, _ = make_disk_slice_and_scribbles()
    rows, cols = np.ogrid[:SLICE_SHAPE[0], :SLICE_SHAPE[1]]
    target_mask = ((rows - 128) ** 2 + (cols - 128) ** 2 <= 60 ** 2).astype(np.uint8)
    torch.manual_seed(0)
    slice_mask_adaptor = SliceMaskAdaptor(IMVSConfig())

    mask = slice_mask_adaptor.interactive_segment_with_custom_target(slice, target_mask)

    assert dice(mask, target_mask) > 0.9
    assert np.array_equal(slice_mask_adaptor.segment(slice), mask)


@pytest.mark.parametrize(
    "target_mask",
    [
        np.ones((128, 128), dtype=np.uint8),
        np.full(SLICE_SHAPE, 255, dtype=np.uint8),
        np.ones(SLICE_SHAPE, dtype=bool),
        np.ones(SLICE_SHAPE, dtype=np.float32),
    ],
    ids=["wrong_shape", "0_255", "bool", "float32"],
)
def test_custom_target_rejects_a_target_mask_that_is_not_uint8_0_1_of_the_slice_shape(imvs, target_mask):
    slice_nd_arr, _ = make_moving_disk_volume(2)

    with pytest.raises(SliceMaskAdaptorInputError):
        imvs.interactive_segment_with_propagate_custom_target(slice_nd_arr, target_mask)


def test_interactive_segment_with_propagate_custom_target_propagates_the_adapted_mask(imvs):
    slice_nd_arr, ground_truth_mask_nd_arr = make_moving_disk_volume(4)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mask_nd_arr = imvs.interactive_segment_with_propagate_custom_target(slice_nd_arr, ground_truth_mask_nd_arr[0])

    assert mask_nd_arr.shape == (4, *SLICE_SHAPE)
    assert np.array_equal(imvs.segment(slice_nd_arr[0]), mask_nd_arr[0])
    assert dice(mask_nd_arr[0], ground_truth_mask_nd_arr[0]) > 0.9
    for slice_index in range(1, 4):
        assert dice(mask_nd_arr[slice_index], ground_truth_mask_nd_arr[slice_index]) > 0.85


def test_interactive_segment_with_propagate_custom_target_rejects_a_long_stack_before_adapting(imvs):
    max_propagation_slices = imvs.volume_mask_tracker.max_propagation_slices
    slice_nd_arr, ground_truth_mask_nd_arr = make_moving_disk_volume(max_propagation_slices + 1)
    mask_before = imvs.segment(slice_nd_arr[0])

    with pytest.raises(VolumeMaskTrackerInputError, match="max_propagation_slices"):
        imvs.interactive_segment_with_propagate_custom_target(slice_nd_arr, ground_truth_mask_nd_arr[0])

    assert np.array_equal(imvs.segment(slice_nd_arr[0]), mask_before)


def test_custom_target_rejects_a_transposed_target_on_a_non_square_slice(imvs):
    # orientation is the caller's job; a transposed target is only detectable when the slice is not square
    rows, cols = np.ogrid[:128, :160]
    disk = ((rows - 50) ** 2 + (cols - 110) ** 2 <= 30 ** 2).astype(np.uint8)
    slice_nd_arr = np.stack([np.where(disk > 0, 200, 60).astype(np.uint8)] * 2)

    with pytest.raises(SliceMaskAdaptorInputError, match="shape"):
        imvs.interactive_segment_with_propagate_custom_target(slice_nd_arr, disk.T.copy())


def test_custom_target_accepts_flipped_and_read_only_targets():
    # a flipped (negative-stride) or read-only target must not crash; the model follows the target as given
    slice, _ = make_disk_slice_and_scribbles()
    rows, cols = np.ogrid[:SLICE_SHAPE[0], :SLICE_SHAPE[1]]
    target_mask = ((rows - 80) ** 2 + (cols - 80) ** 2 <= 30 ** 2).astype(np.uint8)
    read_only_target_mask = target_mask.copy()
    read_only_target_mask.setflags(write=False)
    torch.manual_seed(0)
    slice_mask_adaptor = SliceMaskAdaptor(IMVSConfig())
    slice_mask_adaptor.adaptation_params = {**slice_mask_adaptor.adaptation_params, "max_iterations": MAX_ITERATIONS}

    for given_target_mask in (np.fliplr(target_mask), read_only_target_mask):
        mask = slice_mask_adaptor.interactive_segment_with_custom_target(slice, given_target_mask)
        assert mask.shape == SLICE_SHAPE
