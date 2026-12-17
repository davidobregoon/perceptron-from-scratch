import csv
import math
from pathlib import Path


def load_dataset(file_path):
    dataset = []

    with Path(file_path).open(
        mode="r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {"weight", "height", "label"}

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Invalid CSV columns")

        for line_number, row in enumerate(reader, start=2):
            try:
                weight = float(row["weight"])
                height = float(row["height"])
                label = int(row["label"])
            except (ValueError, TypeError):
                raise ValueError(
                    f"Invalid data at line {line_number}"
                ) from None

            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("Invalid weight")

            if not math.isfinite(height) or height <= 0:
                raise ValueError("Invalid height")

            if label not in (0, 1):
                raise ValueError("Invalid class label")

            dataset.append([weight, height, label])

    if not dataset:
        raise ValueError("Dataset cannot be empty")

    return dataset
