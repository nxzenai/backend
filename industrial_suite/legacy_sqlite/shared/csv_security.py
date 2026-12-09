"""Spreadsheet-safe CSV serialization helpers shared by all suite products."""

import unicodedata


FORMULA_PREFIXES = ("=", "+", "-", "@")


def neutralize_spreadsheet_formula(value):
    """Prefix dangerous text with an apostrophe while preserving numeric values.

    Spreadsheet applications may ignore leading whitespace and control/format
    characters before interpreting a formula.  Inspect past those characters,
    but retain the original value for evidence fidelity.
    """
    if not isinstance(value, str):
        return value
    index = 0
    while index < len(value):
        character = value[index]
        if character.isspace() or unicodedata.category(character) in {"Cc", "Cf"}:
            index += 1
            continue
        break
    if value[index:].startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def neutralize_csv_row(values):
    return [neutralize_spreadsheet_formula(value) for value in values]


def neutralize_csv_dict(row):
    return {key: neutralize_spreadsheet_formula(value) for key, value in row.items()}
