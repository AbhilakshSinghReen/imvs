import pytest

from tests.helpers import make_imvs


@pytest.fixture
def imvs():
    # a fresh instance per test: the dummy sma keeps state between calls
    imvs = make_imvs()
    return imvs
