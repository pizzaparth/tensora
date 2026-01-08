from importlib.metadata import version

import tensora


def test_version_comes_from_the_engine() -> None:
    assert tensora.__version__ == version("tensora-dl")
