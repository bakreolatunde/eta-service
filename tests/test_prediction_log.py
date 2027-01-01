import sqlite3

from eta_service.prediction_log import PredictionLog


def test_close_saves_everything_queued(tmp_path):
    log = PredictionLog(tmp_path / "log.db")
    for _ in range(100):
        log.add(("now", "2024-02-05T08:30:00", 1, 2, 600.0, "1"))
    log.close()
    db = sqlite3.connect(tmp_path / "log.db")
    assert db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 100
    db.close()
