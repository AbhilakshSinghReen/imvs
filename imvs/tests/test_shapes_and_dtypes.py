import numpy as np
import pytest

from imvs import IMVSInputError
from tests.helpers import make_scribbles, make_slice


REGION_GROWING_DELTA = 20.0

SLICE_SHAPES = [(512, 384), (384, 512), (512, 512)]
SLICE_SHAPE_IDS = ["rect1", "rect2", "square"]
SLICE_ND_ARR_SHAPES = [(1, 512, 384), (10, 512, 384), (10, 384, 512), (10, 512, 512)]
SLICE_ND_ARR_SHAPE_IDS = ["single_slice", "rect1", "rect2", "square"]


@pytest.mark.parametrize("slice_shape", SLICE_SHAPES, ids=SLICE_SHAPE_IDS)
def test_segment_shape_and_dtype(imvs, slice_shape):
    mask = imvs.segment(make_slice(slice_shape))

    assert mask.shape == slice_shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 1}


@pytest.mark.parametrize("slice_shape", SLICE_SHAPES, ids=SLICE_SHAPE_IDS)
def test_interactive_segment_shape_and_dtype(imvs, slice_shape):
    scribbles = np.random.randint(0, 2, size=(2, *slice_shape)).astype(np.uint8)

    mask = imvs.interactive_segment(make_slice(slice_shape), scribbles, REGION_GROWING_DELTA)

    assert mask.shape == slice_shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 1}


@pytest.mark.parametrize("slice_nd_arr_shape", SLICE_ND_ARR_SHAPES, ids=SLICE_ND_ARR_SHAPE_IDS)
def test_propagate_shape_and_dtype(imvs, slice_nd_arr_shape):
    first_slice_mask = np.random.randint(0, 2, size=slice_nd_arr_shape[1:]).astype(np.uint8)

    mask_nd_arr = imvs.propagate(make_slice(slice_nd_arr_shape), first_slice_mask)

    assert mask_nd_arr.shape == slice_nd_arr_shape
    assert mask_nd_arr.dtype == np.uint8


@pytest.mark.parametrize("slice_nd_arr_shape", SLICE_ND_ARR_SHAPES, ids=SLICE_ND_ARR_SHAPE_IDS)
def test_interactive_segment_and_propagate_shape_and_dtype(imvs, slice_nd_arr_shape):
    scribbles = np.random.randint(0, 2, size=(2, *slice_nd_arr_shape[1:])).astype(np.uint8)

    mask_nd_arr = imvs.interactive_segment_and_propagate(
        make_slice(slice_nd_arr_shape), scribbles, REGION_GROWING_DELTA
    )

    assert mask_nd_arr.shape == slice_nd_arr_shape
    assert mask_nd_arr.dtype == np.uint8


def test_segment_rejects_non_2d_slice(imvs):
    with pytest.raises(IMVSInputError):
        imvs.segment(make_slice((2, 512, 384)))


def test_interactive_segment_rejects_mismatched_scribbles(imvs):
    with pytest.raises(IMVSInputError):
        imvs.interactive_segment(make_slice((512, 384)), make_scribbles((384, 512)), REGION_GROWING_DELTA)


def test_propagate_rejects_mismatched_first_slice_mask(imvs):
    with pytest.raises(IMVSInputError):
        imvs.propagate(make_slice((10, 512, 384)), np.zeros((384, 512), dtype=np.uint8))
