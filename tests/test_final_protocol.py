from pathlib import Path

import pytest

from scripts.evaluate_selective_final_once import validate_final_protocol


def test_final_protocol_rejects_existing_result(tmp_path: Path) -> None:
    dataset = tmp_path / "final.json"
    dataset.write_text("{}", encoding="utf-8")
    output = tmp_path / "result.json"
    output.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        validate_final_protocol(dataset, {}, {}, output)
