"""Safe writes for the forecast registry: live forecasts cannot be produced again."""

from __future__ import annotations

import os
import shutil
from datetime import date
from pathlib import Path

import pandas as pd

KEEP_BACKUPS = 30  # one per day with a write


def save_with_backup(df: pd.DataFrame, path: Path) -> None:
    """Replace ``path`` in one step, then copy it to ``backups/<name>_<today>.parquet``.

    An interrupted write leaves the old file intact. A wrong write can be undone from
    the copy of the previous day. The copies are on the same disk: they do not cover its loss.
    """
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)

    backup_dir = path.parent / "backups"
    backup_dir.mkdir(exist_ok=True)
    shutil.copy2(path, backup_dir / f"{path.stem}_{date.today().isoformat()}.parquet")
    for old in sorted(backup_dir.glob(f"{path.stem}_*.parquet"))[:-KEEP_BACKUPS]:
        old.unlink()
