import logging

from stock_intelligence import config


def test_base_dir_is_the_repository_root():
    assert (config.BASE_DIR / "pyproject.toml").exists()


def test_every_ticker_has_a_name():
    universe = config.load_universe()
    assert set(universe["tickers"]) <= set(universe["names"])


def test_setup_logging_writes_to_the_named_file(tmp_path, monkeypatch):
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])  # drop pytest's own: basicConfig does nothing if there are any
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    config.setup_logging("job")
    logging.getLogger("x").info("hello")
    root.handlers[0].close()
    assert "INFO - hello" in (tmp_path / "logs" / "job.log").read_text()
