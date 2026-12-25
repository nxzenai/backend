"""Bounds for .xlsx workbooks (zip archives) before they are parsed."""

import zipfile

XLSX_MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
XLSX_MAX_ENTRIES = 2000
XLSX_MAX_COMPRESSION_RATIO = 200


def check_xlsx_bounds(fileobj) -> None:
    """Reject .xlsx archives whose decompressed size or compression ratio could exhaust memory."""
    try:
        with zipfile.ZipFile(fileobj) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise ValueError("The Excel file is not a valid .xlsx workbook.") from exc
    if len(entries) > XLSX_MAX_ENTRIES:
        raise ValueError("The Excel workbook contains too many parts.")
    total = sum(entry.file_size for entry in entries)
    if total > XLSX_MAX_UNCOMPRESSED_BYTES:
        raise ValueError("The Excel workbook expands beyond the supported size.")
    for entry in entries:
        if entry.file_size > 1024 * 1024 and entry.file_size > XLSX_MAX_COMPRESSION_RATIO * max(entry.compress_size, 1):
            raise ValueError("The Excel workbook is compressed beyond the supported ratio.")
