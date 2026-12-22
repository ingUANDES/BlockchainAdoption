import os
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--material", default=os.environ.get("JCS_CODE"),
                     help="carpeta code del material de Jalan et alii "
                          "(o variable JCS_CODE)")


@pytest.fixture(scope="session")
def material(request):
    ruta = request.config.getoption("--material")
    if not ruta:
        pytest.skip("sin material de los autores (--material o JCS_CODE)")
    ruta = Path(ruta)
    if not (ruta / "data" / "oecd").is_dir():
        pytest.fail(f"{ruta} no contiene data/oecd/")
    return ruta
