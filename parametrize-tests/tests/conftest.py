import pathlib

import pytest


@pytest.fixture(name="config_dir")
def config_dir_fixture():
    return pathlib.Path(__file__).parent / "config"
