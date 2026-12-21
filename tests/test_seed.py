import sqlite3
from pathlib import Path

from scripts.seed_fleet_db import seed_fleet_database


def test_seed_fleet_database_creates_expected_tables_and_row_counts(tmp_path: Path):
    db_path = tmp_path / "fleet.db"
    result_path = seed_fleet_database(db_path)
    assert result_path == db_path
    assert db_path.exists()

    conn = sqlite3.connect(db_path)
    try:
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("vehicles", "trips", "fuel_logs", "maintenance_events")
        }
        assert counts["vehicles"] == 25
        assert counts["trips"] == 2500
        assert counts["fuel_logs"] == 2000
        assert counts["maintenance_events"] == 450

        orphan_trips = conn.execute(
            "SELECT COUNT(*) FROM trips t LEFT JOIN vehicles v ON v.id = t.vehicle_id WHERE v.id IS NULL"
        ).fetchone()[0]
        assert orphan_trips == 0
    finally:
        conn.close()


def test_seed_fleet_database_is_deterministic(tmp_path: Path):
    db1 = seed_fleet_database(tmp_path / "fleet1.db")
    db2 = seed_fleet_database(tmp_path / "fleet2.db")

    conn1 = sqlite3.connect(db1)
    conn2 = sqlite3.connect(db2)
    try:
        rows1 = conn1.execute("SELECT unit_code, odometer_km FROM vehicles ORDER BY id").fetchall()
        rows2 = conn2.execute("SELECT unit_code, odometer_km FROM vehicles ORDER BY id").fetchall()
        assert rows1 == rows2

        trips1 = conn1.execute("SELECT vehicle_id, distance_km, driver_name FROM trips ORDER BY id LIMIT 20").fetchall()
        trips2 = conn2.execute("SELECT vehicle_id, distance_km, driver_name FROM trips ORDER BY id LIMIT 20").fetchall()
        assert trips1 == trips2
    finally:
        conn1.close()
        conn2.close()
