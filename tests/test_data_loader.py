import pytest

from src.data_loader import load_dataset


def test_load_valid_dataset(tmp_path):
    file = tmp_path / "valid.csv"

    file.write_text(
        "weight,height,label\n4,23,0\n20,50,1\n",
        encoding="utf-8"
    )

    assert load_dataset(file) == [
        [4.0, 23.0, 0],
        [20.0, 50.0, 1]
    ]


@pytest.mark.parametrize("row", [
    "-4,23,0",
    "4,-23,0",
    "4,23,2",
    "abc,23,0",
    "nan,23,0",
    "4,inf,0"
])
def test_invalid_data(tmp_path, row):
    file = tmp_path / "invalid.csv"

    file.write_text(
        f"weight,height,label\n{row}\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_dataset(file)


def test_empty_dataset(tmp_path):
    file = tmp_path / "empty.csv"

    file.write_text(
        "weight,height,label\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_dataset(file)


def test_invalid_columns(tmp_path):
    file = tmp_path / "columns.csv"

    file.write_text(
        "a,b,c\n4,23,0\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_dataset(file)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")
