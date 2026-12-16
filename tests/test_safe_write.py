import pandas as pd
import pytest

from stock_intelligence import safe_write
from stock_intelligence.safe_write import save_with_backup


def test_saves_the_file_and_a_copy_of_the_day(tmp_path):
    path = tmp_path / "registry.parquet"
    save_with_backup(pd.DataFrame({"x": [1]}), path)
    save_with_backup(pd.DataFrame({"x": [1, 2]}), path)
    copies = list((tmp_path / "backups").iterdir())
    assert len(copies) == 1
    assert len(pd.read_parquet(path)) == len(pd.read_parquet(copies[0])) == 2


def test_interrupted_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "registry.parquet"
    save_with_backup(pd.DataFrame({"x": [1]}), path)

    def interrupted(self, target, **kwargs):
        target.write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(OSError):
        save_with_backup(pd.DataFrame({"x": [1, 2]}), path)
    assert pd.read_parquet(path)["x"].tolist() == [1]


def test_only_the_latest_copies_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(safe_write, "KEEP_BACKUPS", 2)
    (tmp_path / "backups").mkdir()
    for day in ("2020-01-01", "2020-01-02", "2020-01-03"):
        (tmp_path / "backups" / f"registry_{day}.parquet").touch()
    save_with_backup(pd.DataFrame({"x": [1]}), tmp_path / "registry.parquet")
    names = sorted(p.name for p in (tmp_path / "backups").iterdir())
    assert len(names) == 2 and names[0] == "registry_2020-01-03.parquet"
