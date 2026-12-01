import numpy as np
import pytest

from imvs import IMVS, IMVSConfig, IMVSWindowNotSetError
from tests.helpers import make_imvs, make_scribbles, make_slice


SLICE_SHAPE = (512, 384)
REGION_GROWING_DELTA = 20.0
# the blob's centre is in the middle 40% of each axis and its radius at most 25%,
# so it never reaches the outer 5%: strokes in the corners are always outside it
STROKE_SIZE = 10


def test_imvs_warns_that_it_is_a_placeholder():
    with pytest.warns(UserWarning, match="placeholder"):
        make_imvs()


def test_segment_requires_a_window():
    imvs = IMVS(IMVSConfig())

    with pytest.raises(IMVSWindowNotSetError):
        imvs.segment(make_slice(SLICE_SHAPE))


def test_first_segment_returns_a_non_empty_blob(imvs):
    mask = imvs.segment(make_slice(SLICE_SHAPE))

    assert mask.any()
    assert not mask.all()


def test_segment_returns_the_same_mask_again(imvs):
    first_mask = imvs.segment(make_slice(SLICE_SHAPE))
    second_mask = imvs.segment(make_slice(SLICE_SHAPE))

    assert np.array_equal(first_mask, second_mask)


def test_interactive_segment_adds_foreground_and_removes_background(imvs):
    slice = make_slice(SLICE_SHAPE)
    mask_before = imvs.segment(slice)
    background_pixel = tuple(np.argwhere(mask_before == 0)[0])
    foreground_pixel = tuple(np.argwhere(mask_before == 1)[0])
    scribbles = make_scribbles(SLICE_SHAPE)
    scribbles[0][background_pixel] = 1
    scribbles[1][foreground_pixel] = 1

    mask_after = imvs.interactive_segment(slice, scribbles, REGION_GROWING_DELTA)

    assert mask_after[background_pixel] == 1
    assert mask_after[foreground_pixel] == 0
    assert int((mask_after != mask_before).sum()) == 2


def test_foreground_stroke_adds_exactly_its_pixels(imvs):
    slice = make_slice(SLICE_SHAPE)
    mask_before = imvs.segment(slice)
    scribbles = make_scribbles(SLICE_SHAPE)
    scribbles[0][:STROKE_SIZE, :STROKE_SIZE] = 1

    mask_after = imvs.interactive_segment(slice, scribbles, REGION_GROWING_DELTA)

    assert int(mask_after.sum()) - int(mask_before.sum()) == STROKE_SIZE * STROKE_SIZE


def test_segment_returns_the_mask_saved_by_interactive_segment(imvs):
    slice = make_slice(SLICE_SHAPE)
    imvs.segment(slice)
    scribbles = make_scribbles(SLICE_SHAPE)
    scribbles[0][:STROKE_SIZE, :STROKE_SIZE] = 1

    interactive_mask = imvs.interactive_segment(slice, scribbles, REGION_GROWING_DELTA)
    segment_mask = imvs.segment(slice)

    assert np.array_equal(segment_mask, interactive_mask)


def test_corrections_accumulate_across_rounds(imvs):
    slice = make_slice(SLICE_SHAPE)
    mask_before = imvs.segment(slice)
    first_scribbles = make_scribbles(SLICE_SHAPE)
    first_scribbles[0][:STROKE_SIZE, :STROKE_SIZE] = 1
    second_scribbles = make_scribbles(SLICE_SHAPE)
    second_scribbles[0][-STROKE_SIZE:, -STROKE_SIZE:] = 1

    imvs.interactive_segment(slice, first_scribbles, REGION_GROWING_DELTA)
    mask_after = imvs.interactive_segment(slice, second_scribbles, REGION_GROWING_DELTA)

    assert int(mask_after.sum()) - int(mask_before.sum()) == 2 * STROKE_SIZE * STROKE_SIZE


def test_editing_a_returned_mask_does_not_change_the_saved_mask(imvs):
    slice = make_slice(SLICE_SHAPE)
    mask = imvs.segment(slice)
    expected_mask = mask.copy()

    mask[:] = 0

    assert np.array_equal(imvs.segment(slice), expected_mask)


def test_new_instances_do_not_share_state():
    first_imvs = make_imvs()
    second_imvs = make_imvs()
    slice = make_slice(SLICE_SHAPE)
    scribbles = make_scribbles(SLICE_SHAPE)
    scribbles[0][:STROKE_SIZE, :STROKE_SIZE] = 1

    first_imvs.interactive_segment(slice, scribbles, REGION_GROWING_DELTA)

    assert not second_imvs.segment(slice)[:STROKE_SIZE, :STROKE_SIZE].any()


def test_propagate_repeats_the_first_slice_mask(imvs):
    slice_nd_arr = make_slice((5, *SLICE_SHAPE))
    first_slice_mask = np.zeros(SLICE_SHAPE, dtype=np.uint8)
    first_slice_mask[100:200, 50:150] = 1

    mask_nd_arr = imvs.propagate(slice_nd_arr, first_slice_mask)

    for mask in mask_nd_arr:
        assert np.array_equal(mask, first_slice_mask)


def test_interactive_segment_and_propagate_repeats_the_corrected_first_slice_mask(imvs):
    slice_nd_arr = make_slice((5, *SLICE_SHAPE))
    scribbles = make_scribbles(SLICE_SHAPE)
    scribbles[0][:STROKE_SIZE, :STROKE_SIZE] = 1

    mask_nd_arr = imvs.interactive_segment_and_propagate(slice_nd_arr, scribbles, REGION_GROWING_DELTA)

    assert mask_nd_arr[0][:STROKE_SIZE, :STROKE_SIZE].all()
    for mask in mask_nd_arr[1:]:
        assert np.array_equal(mask, mask_nd_arr[0])
    assert np.array_equal(imvs.segment(slice_nd_arr[0]), mask_nd_arr[0])
