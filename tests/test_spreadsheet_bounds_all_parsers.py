"""Every .xlsx parser applies the decompression bound before pandas reads the workbook."""
import asyncio
import io
import os
import zipfile

os.environ["DEBUG"] = "false"

import pandas as pd
import pytest
from starlette.datastructures import UploadFile

from app.core import spreadsheet_limits


def _bomb() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/worksheets/sheet1.xml", b"0" * (4 * 1024 * 1024))
    return buffer.getvalue()


def _workbook() -> bytes:
    buffer = io.BytesIO()
    pd.DataFrame({"text": ["good", "bad"], "label": [1, 0]}).to_excel(buffer, index=False)
    return buffer.getvalue()


@pytest.fixture
def no_excel_parse(monkeypatch):
    """Fail loudly if pandas is reached with a bomb."""
    calls = []
    real = pd.read_excel

    def guarded(source, *args, **kwargs):
        calls.append(1)
        return real(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_excel", guarded)
    return calls


def test_eda_loader_rejects_bomb_before_parsing(tmp_path, no_excel_parse):
    from app.modules.eda.exceptions import EDAInvalidRequest
    from app.modules.eda.services.dataframe_loader import load_dataframe

    path = tmp_path / "bomb.xlsx"
    path.write_bytes(_bomb())
    with pytest.raises(EDAInvalidRequest):
        load_dataframe(path, ".xlsx")
    assert no_excel_parse == []

    good = tmp_path / "good.xlsx"
    good.write_bytes(_workbook())
    assert len(load_dataframe(good, ".xlsx")) == 2


def test_autonlp_loader_rejects_bomb_before_parsing(no_excel_parse):
    from app.modules.autonlp.dataset_loader import load_nlp_dataset
    from app.modules.autonlp.exceptions import InvalidDatasetError

    bomb = UploadFile(file=io.BytesIO(_bomb()), filename="bomb.xlsx")
    with pytest.raises(InvalidDatasetError):
        asyncio.run(load_nlp_dataset(bomb))
    assert no_excel_parse == []

    contents = _bomb()
    with pytest.raises(InvalidDatasetError):
        asyncio.run(load_nlp_dataset(UploadFile(file=io.BytesIO(contents), filename="bomb.xlsx"), contents))
    assert no_excel_parse == []


def test_ai_job_worker_rejects_bomb_before_parsing(no_excel_parse):
    from app.core.ai_job_worker import _load_nlp_dataframe

    with pytest.raises(ValueError, match="ratio"):
        _load_nlp_dataframe(_bomb(), "bomb.xlsx")
    assert no_excel_parse == []


def test_automl_router_uses_the_shared_helper():
    from app.modules.automl import router
    assert router.check_xlsx_bounds is spreadsheet_limits.check_xlsx_bounds
