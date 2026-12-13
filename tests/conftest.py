import os
import shutil
import tempfile

# must be set BEFORE app modules are imported, so tests never touch real data/
_TMP = tempfile.mkdtemp(prefix="ri_test_")
os.environ["DATA_DIR"] = _TMP
os.environ["DATABASE_URL"] = ""

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.db import Base, engine
from app.main import app


@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    shutil.rmtree(settings.raw_dir, ignore_errors=True)
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(app) as c:
        yield c


def pdf_bytes(tag: str = "a") -> bytes:
    return f"%PDF-1.4\n% test document {tag}\n%%EOF\n".encode()
