from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

HUBS = [
    "Chicago Hub",
    "Dallas Hub",
    "Atlanta Hub",
    "Denver Hub",
    "Phoenix Hub",
    "Seattle Hub",
]

VEHICLE_SPECS = [
    ("Freightliner Cascadia", "heavy_truck", "diesel"),
    ("Volvo VNL 760", "heavy_truck", "diesel"),
    ("Kenworth T680", "heavy_truck", "diesel"),
    ("Ford E-Transit", "cargo_van", "electric"),
    ("Mercedes Sprinter 2500", "cargo_van", "diesel"),
    ("Isuzu NPR-HD", "box_truck", "diesel"),
    ("Rivian EDV 700", "cargo_van", "electric"),
]

DRIVERS = [
    "Marcus Vance",
    "Elena Rostova",
    "Devon Brooks",
    "Priya Nair",
    "Carlos Mendez",
    "Hannah Abbott",
    "Tariq Al-Mansoor",
    "Nora Lindqvist",
    "Kenji Takahashi",
    "Rachel Okafor",
    "Samir Patel",
    "Lucas Meyer",
]

MAINTENANCE_CATEGORIES = [
    ("brake_service", "medium", (220.0, 950.0), (2.0, 8.0), "Pad and rotor inspection/replacement"),
    ("tire_replacement", "medium", (350.0, 1400.0), (2.0, 6.0), "Replaced worn drive-axle tires"),
    ("preventive_pm", "low", (140.0, 420.0), (1.5, 4.0), "Scheduled fluid and filter service"),
    ("engine_diagnostics", "high", (650.0, 3200.0), (6.0, 28.0), "Sensor fault and EGR valve cleaning"),
    ("battery_thermal", "medium", (300.0, 1600.0), (3.0, 12.0), "HV cooling loop check and calibration"),
    ("transmission_repair", "critical", (1500.0, 5400.0), (14.0, 48.0), "Clutch actuator and gearbox service"),
]

REFERENCE_END = datetime(2026, 6, 30, 18, 0, 0)


def seed_fleet_database(db_path: Path, force: bool = False) -> Path:
    """Create and deterministically populate the Fleet & Telemetry SQLite database."""
    db_path = Path(db_path)
    if db_path.exists() and not force:
        return db_path

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists() and force:
        db_path.unlink()

    rng = random.Random(42)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;

            CREATE TABLE vehicles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unit_code TEXT NOT NULL UNIQUE,
                make_model TEXT NOT NULL,
                vehicle_type TEXT NOT NULL,
                fuel_type TEXT NOT NULL,
                odometer_km INTEGER NOT NULL,
                home_hub TEXT NOT NULL,
                status TEXT NOT NULL
            );

            CREATE TABLE trips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id INTEGER NOT NULL REFERENCES vehicles(id),
                driver_name TEXT NOT NULL,
                origin_hub TEXT NOT NULL,
                destination_hub TEXT NOT NULL,
                distance_km REAL NOT NULL,
                duration_min INTEGER NOT NULL,
                idle_min INTEGER NOT NULL,
                cargo_kg INTEGER NOT NULL,
                started_at TEXT NOT NULL
            );

            CREATE TABLE fuel_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id INTEGER NOT NULL REFERENCES vehicles(id),
                liters REAL NOT NULL,
                cost_per_liter REAL NOT NULL,
                total_cost REAL NOT NULL,
                station_city TEXT NOT NULL,
                logged_at TEXT NOT NULL
            );

            CREATE TABLE maintenance_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id INTEGER NOT NULL REFERENCES vehicles(id),
                category TEXT NOT NULL,
                severity TEXT NOT NULL,
                cost REAL NOT NULL,
                downtime_hours REAL NOT NULL,
                event_date TEXT NOT NULL,
                notes TEXT NOT NULL
            );

            CREATE INDEX idx_trips_vehicle ON trips(vehicle_id);
            CREATE INDEX idx_trips_started_at ON trips(started_at);
            CREATE INDEX idx_fuel_vehicle ON fuel_logs(vehicle_id);
            CREATE INDEX idx_maint_vehicle ON maintenance_events(vehicle_id);
            """
        )

        vehicles_rows = []
        vehicle_fuel_types: dict[int, str] = {}
        for idx in range(1, 26):
            make_model, vtype, fuel_type = VEHICLE_SPECS[(idx - 1) % len(VEHICLE_SPECS)]
            unit_code = f"FLT-{100 + idx}"
            odometer = rng.randint(18_000, 295_000)
            home_hub = HUBS[(idx - 1) % len(HUBS)]
            status = "maintenance" if idx in {7, 19} else ("idle" if idx == 23 else "active")
            vehicles_rows.append(
                (unit_code, make_model, vtype, fuel_type, odometer, home_hub, status)
            )
            vehicle_fuel_types[idx] = fuel_type

        conn.executemany(
            """
            INSERT INTO vehicles (unit_code, make_model, vehicle_type, fuel_type, odometer_km, home_hub, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            vehicles_rows,
        )

        trips_rows = []
        for _ in range(2500):
            vehicle_id = rng.randint(1, 25)
            origin = rng.choice(HUBS)
            dest = rng.choice([h for h in HUBS if h != origin])
            distance = round(rng.uniform(45.0, 980.0), 1)
            duration = int(distance / rng.uniform(0.95, 1.35)) + rng.randint(10, 45)
            idle = rng.randint(4, 65)
            cargo = rng.randint(400, 18_500)
            offset_min = rng.randint(0, 180 * 24 * 60)
            started_at = (REFERENCE_END - timedelta(minutes=offset_min)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            trips_rows.append(
                (
                    vehicle_id,
                    rng.choice(DRIVERS),
                    origin,
                    dest,
                    distance,
                    duration,
                    idle,
                    cargo,
                    started_at,
                )
            )

        conn.executemany(
            """
            INSERT INTO trips (vehicle_id, driver_name, origin_hub, destination_hub, distance_km, duration_min, idle_min, cargo_kg, started_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            trips_rows,
        )

        diesel_vehicles = [vid for vid, ftype in vehicle_fuel_types.items() if ftype == "diesel"]
        fuel_rows = []
        for _ in range(2000):
            vehicle_id = rng.choice(diesel_vehicles)
            liters = round(rng.uniform(45.0, 420.0), 2)
            cpl = round(rng.uniform(0.98, 1.48), 3)
            total_cost = round(liters * cpl, 2)
            city = rng.choice(HUBS).replace(" Hub", "")
            offset_min = rng.randint(0, 180 * 24 * 60)
            logged_at = (REFERENCE_END - timedelta(minutes=offset_min)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            fuel_rows.append((vehicle_id, liters, cpl, total_cost, city, logged_at))

        conn.executemany(
            """
            INSERT INTO fuel_logs (vehicle_id, liters, cost_per_liter, total_cost, station_city, logged_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            fuel_rows,
        )

        maint_rows = []
        for _ in range(450):
            vehicle_id = rng.randint(1, 25)
            cat, sev, cost_range, down_range, note = rng.choice(MAINTENANCE_CATEGORIES)
            cost = round(rng.uniform(*cost_range), 2)
            downtime = round(rng.uniform(*down_range), 1)
            offset_days = rng.randint(0, 180)
            event_date = (REFERENCE_END - timedelta(days=offset_days)).strftime("%Y-%m-%d")
            maint_rows.append((vehicle_id, cat, sev, cost, downtime, event_date, note))

        conn.executemany(
            """
            INSERT INTO maintenance_events (vehicle_id, category, severity, cost, downtime_hours, event_date, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            maint_rows,
        )

        conn.commit()
    finally:
        conn.close()

    return db_path


if __name__ == "__main__":
    target = seed_fleet_database(Path("data/fleet_telemetry.db"), force=True)
    print(f"Seeded Fleet & Telemetry database at {target.resolve()}")
