from __future__ import annotations

from pathlib import Path

from PIL import Image

from scripts.prepare_fer2013 import prepare_from_csv


def test_prepare_from_csv_writes_label_folder_images(tmp_path: Path) -> None:
    csv_path = tmp_path / "fer2013.csv"
    pixels = " ".join(["0"] * (48 * 48))
    csv_path.write_text(f"emotion,pixels,Usage\n3,{pixels},Training\n", encoding="utf-8")

    count = prepare_from_csv(csv_path, tmp_path / "prepared", split="train")

    output_file = tmp_path / "prepared" / "train" / "happy" / "0000001.png"
    assert count == 1
    assert output_file.exists()
    with Image.open(output_file) as image:
        assert image.size == (48, 48)
        assert image.mode == "L"


def test_prepare_from_csv_auto_uses_usage_column(tmp_path: Path) -> None:
    csv_path = tmp_path / "fer2013.csv"
    pixels = " ".join(["0"] * (48 * 48))
    csv_path.write_text(
        "\n".join(
            [
                "emotion,pixels,Usage",
                f"6,{pixels},Training",
                f"4,{pixels},PublicTest",
                f"5,{pixels},PrivateTest",
            ]
        ),
        encoding="utf-8",
    )

    count = prepare_from_csv(csv_path, tmp_path / "prepared", split="auto")

    assert count == 3
    assert (tmp_path / "prepared" / "train" / "neutral" / "0000001.png").exists()
    assert (tmp_path / "prepared" / "valid" / "sad" / "0000002.png").exists()
    assert (tmp_path / "prepared" / "test" / "surprise" / "0000003.png").exists()
