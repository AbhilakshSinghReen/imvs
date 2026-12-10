import pytest

from tests.helpers import make_imvs


@pytest.fixture(scope="module")
def imvs():
    # one instance per test module since loading the model takes a few seconds
    imvs = make_imvs()
    return imvs
