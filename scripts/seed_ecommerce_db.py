from __future__ import annotations

import os
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Neha", "Kabir", "Meera",
    "Arjun", "Isha", "Siddharth", "Kavya", "Aditya", "Diya", "Karan", "Sneha",
    "Liam", "Maya", "Noah", "Elena", "Ethan", "Chloe", "Lucas", "Aria",
]

LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Nair", "Mehta", "Reddy", "Kulkarni", "Iyer",
    "Gupta", "Joshi", "Rao", "Malhotra", "Kapoor", "Bhat", "Das", "Menon",
    "Chen", "Brooks", "Meyer", "Vance",
]

CITIES_STATES = [
    ("Bengaluru", "Karnataka"),
    ("Mumbai", "Maharashtra"),
    ("New Delhi", "Delhi"),
    ("Hyderabad", "Telangana"),
    ("Pune", "Maharashtra"),
    ("Chennai", "Tamil Nadu"),
    ("Ahmedabad", "Gujarat"),
    ("Kolkata", "West Bengal"),
    ("Jaipur", "Rajasthan"),
    ("Kochi", "Kerala"),
    ("Chandigarh", "Chandigarh"),
    ("Indore", "Madhya Pradesh"),
    ("Surat", "Gujarat"),
    ("Lucknow", "Uttar Pradesh"),
]

SEGMENTS = ["New", "Regular", "VIP"]
SEGMENT_WEIGHTS = [0.25, 0.55, 0.20]

PRODUCT_CATALOG = [
    # Electronics (8)
    ("EL-101", "Wireless Noise-Canceling Headphones", "Electronics", 149.0, 82.0),
    ("EL-102", "USB-C GaN 65W Charger", "Electronics", 39.0, 17.5),
    ("EL-103", "Mechanical Keyboard TKL", "Electronics", 119.0, 61.0),
    ("EL-104", "4K Webcam Pro", "Electronics", 89.0, 44.0),
    ("EL-105", "Portable SSD 1TB", "Electronics", 109.0, 64.0),
    ("EL-106", "Smart Fitness Watch", "Electronics", 179.0, 96.0),
    ("EL-107", "Bluetooth Desk Speaker", "Electronics", 69.0, 34.0),
    ("EL-108", "Ergonomic Wireless Mouse", "Electronics", 49.0, 21.0),
    # Apparel (8)
    ("AP-201", "Merino Crewneck Sweater", "Apparel", 74.0, 31.0),
    ("AP-202", "Stretch Chino Trousers", "Apparel", 58.0, 23.0),
    ("AP-203", "Breathable Running Tee", "Apparel", 28.0, 10.5),
    ("AP-204", "Lightweight Rain Shell", "Apparel", 95.0, 42.0),
    ("AP-205", "Organic Cotton Hoodie", "Apparel", 64.0, 26.0),
    ("AP-206", "Linen Button-Down Shirt", "Apparel", 52.0, 21.0),
    ("AP-207", "Thermal Fleece Pullover", "Apparel", 68.0, 29.0),
    ("AP-208", "Tailored Denim Jacket", "Apparel", 88.0, 39.0),
    # Home (8)
    ("HM-301", "Ceramic Pour-Over Kettle", "Home", 54.0, 22.0),
    ("HM-302", "HEPA Air Purifier Mini", "Home", 129.0, 68.0),
    ("HM-303", "Weighted Cotton Throw Blanket", "Home", 79.0, 34.0),
    ("HM-304", "LED Desk Task Lamp", "Home", 44.0, 18.0),
    ("HM-305", "Insulated French Press", "Home", 48.0, 19.5),
    ("HM-306", "Bamboo Monitor Stand", "Home", 42.0, 17.0),
    ("HM-307", "Cast Iron Skillet 10-inch", "Home", 56.0, 24.0),
    ("HM-308", "Ultrasonic Aroma Diffuser", "Home", 36.0, 14.0),
    # Fitness (8)
    ("FT-401", "Adjustable Dumbbell Set", "Fitness", 165.0, 88.0),
    ("FT-402", "Non-Slip TPE Yoga Mat", "Fitness", 38.0, 14.5),
    ("FT-403", "Percussion Massage Gun", "Fitness", 115.0, 52.0),
    ("FT-404", "Resistance Band Kit", "Fitness", 29.0, 10.0),
    ("FT-405", "Insulated Steel Water Bottle 1L", "Fitness", 26.0, 9.5),
    ("FT-406", "Weighted Speed Jump Rope", "Fitness", 24.0, 8.5),
    ("FT-407", "Foam Muscle Roller", "Fitness", 32.0, 11.5),
    ("FT-408", "Pull-Up Bar Doorway Mount", "Fitness", 46.0, 19.0),
    # Accessories (8)
    ("AC-501", "RFID Leather Cardholder", "Accessories", 34.0, 12.0),
    ("AC-502", "Waterproof Laptop Backpack", "Accessories", 84.0, 36.0),
    ("AC-503", "Polarized Aviator Sunglasses", "Accessories", 59.0, 21.0),
    ("AC-504", "Braided USB-C Cable 2-Pack", "Accessories", 19.0, 5.5),
    ("AC-505", "Travel Tech Organizer Pouch", "Accessories", 31.0, 11.0),
    ("AC-506", "Canvas Weekender Duffel", "Accessories", 92.0, 41.0),
    ("AC-507", "Minimalist Nylon Watch Strap", "Accessories", 22.0, 6.5),
    ("AC-508", "Aluminum Phone Stand", "Accessories", 27.0, 9.0),
]

PAYMENT_MODES = ["UPI", "Card", "COD", "NetBanking"]
PAYMENT_WEIGHTS = [0.42, 0.31, 0.16, 0.11]

NON_RETURN_STATUSES = ["Delivered", "Shipped", "Processing", "Cancelled"]
NON_RETURN_WEIGHTS = [0.76, 0.10, 0.06, 0.08]

RETURN_REASONS = ["Defective", "Wrong Size", "Late Delivery", "Changed Mind", "Damaged"]
REFUND_STATUSES = ["Processed", "Pending", "Rejected"]
REFUND_WEIGHTS = [0.72, 0.18, 0.10]

REFERENCE_END = datetime(2026, 12, 21, 18, 0, 0)


def seed_ecommerce_database(db_path: Path, force: bool = False) -> Path:
    """Create and deterministically populate the E-Commerce Orders SQLite database."""
    db_path = Path(db_path)
    if db_path.exists() and not force:
        return db_path

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    rng = random.Random(42)
    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;

            CREATE TABLE customers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                city TEXT NOT NULL,
                state TEXT NOT NULL,
                signup_date TEXT NOT NULL,
                segment TEXT NOT NULL CHECK (segment IN ('New', 'Regular', 'VIP'))
            );

            CREATE TABLE products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                category TEXT NOT NULL CHECK (category IN ('Electronics', 'Apparel', 'Home', 'Fitness', 'Accessories')),
                unit_price REAL NOT NULL,
                cost_price REAL NOT NULL,
                stock_qty INTEGER NOT NULL
            );

            CREATE TABLE orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id INTEGER NOT NULL REFERENCES customers(id),
                product_id INTEGER NOT NULL REFERENCES products(id),
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                discount_amount REAL NOT NULL,
                total_amount REAL NOT NULL,
                payment_mode TEXT NOT NULL CHECK (payment_mode IN ('UPI', 'Card', 'COD', 'NetBanking')),
                order_status TEXT NOT NULL CHECK (order_status IN ('Delivered', 'Shipped', 'Processing', 'Cancelled', 'Returned')),
                ordered_at TEXT NOT NULL
            );

            CREATE TABLE returns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id INTEGER NOT NULL UNIQUE REFERENCES orders(id),
                reason TEXT NOT NULL CHECK (reason IN ('Defective', 'Wrong Size', 'Late Delivery', 'Changed Mind', 'Damaged')),
                refund_amount REAL NOT NULL,
                refund_status TEXT NOT NULL CHECK (refund_status IN ('Processed', 'Pending', 'Rejected')),
                returned_at TEXT NOT NULL
            );

            CREATE INDEX idx_customers_city ON customers(city);
            CREATE INDEX idx_products_category ON products(category);
            CREATE INDEX idx_orders_customer ON orders(customer_id);
            CREATE INDEX idx_orders_product ON orders(product_id);
            CREATE INDEX idx_orders_ordered_at ON orders(ordered_at);
            CREATE INDEX idx_returns_order ON returns(order_id);
            """
        )

        # 1. Seed 200 customers
        customers_rows = []
        for idx in range(1, 201):
            fname = rng.choice(FIRST_NAMES)
            lname = rng.choice(LAST_NAMES)
            full_name = f"{fname} {lname}"
            email = f"{fname.lower()}.{lname.lower()}.{idx}@example.com"
            city, state = rng.choice(CITIES_STATES)
            signup_days_ago = rng.randint(15, 540)
            signup_date = (REFERENCE_END - timedelta(days=signup_days_ago)).strftime("%Y-%m-%d")
            segment = rng.choices(SEGMENTS, weights=SEGMENT_WEIGHTS, k=1)[0]
            customers_rows.append((full_name, email, city, state, signup_date, segment))

        conn.executemany(
            """
            INSERT INTO customers (full_name, email, city, state, signup_date, segment)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            customers_rows,
        )

        # 2. Seed 40 products
        products_rows = []
        product_prices: dict[int, float] = {}
        product_categories: dict[int, str] = {}
        for idx, (sku, name, category, unit_price, cost_price) in enumerate(PRODUCT_CATALOG, start=1):
            stock_qty = rng.randint(12, 240)
            products_rows.append((sku, name, category, unit_price, cost_price, stock_qty))
            product_prices[idx] = unit_price
            product_categories[idx] = category

        conn.executemany(
            """
            INSERT INTO products (sku, name, category, unit_price, cost_price, stock_qty)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            products_rows,
        )

        # 3. Seed 3,000 orders across the last 180 days (6 months)
        # Weight Electronics/Home slightly higher for revenue and Apparel higher for returns
        returned_indices = set(rng.sample(range(3000), 350))
        orders_rows = []
        order_meta: list[tuple[int, float, datetime, str]] = []

        for order_idx in range(3000):
            customer_id = rng.randint(1, 200)
            product_id = rng.randint(1, len(PRODUCT_CATALOG))
            unit_price = product_prices[product_id]
            quantity = rng.choices([1, 2, 3, 4], weights=[0.64, 0.23, 0.09, 0.04], k=1)[0]
            gross = round(unit_price * quantity, 2)
            discount_pct = rng.choices([0.0, 0.05, 0.10, 0.15], weights=[0.58, 0.18, 0.16, 0.08], k=1)[0]
            discount_amount = round(gross * discount_pct, 2)
            total_amount = round(gross - discount_amount, 2)
            payment_mode = rng.choices(PAYMENT_MODES, weights=PAYMENT_WEIGHTS, k=1)[0]
            offset_min = rng.randint(0, 180 * 24 * 60)
            ordered_dt = REFERENCE_END - timedelta(minutes=offset_min)
            ordered_at = ordered_dt.strftime("%Y-%m-%d %H:%M:%S")

            if order_idx in returned_indices:
                status = "Returned"
            else:
                status = rng.choices(NON_RETURN_STATUSES, weights=NON_RETURN_WEIGHTS, k=1)[0]

            orders_rows.append(
                (
                    customer_id,
                    product_id,
                    quantity,
                    unit_price,
                    discount_amount,
                    total_amount,
                    payment_mode,
                    status,
                    ordered_at,
                )
            )
            order_meta.append((order_idx + 1, total_amount, ordered_dt, product_categories[product_id]))

        conn.executemany(
            """
            INSERT INTO orders (
                customer_id, product_id, quantity, unit_price,
                discount_amount, total_amount, payment_mode, order_status, ordered_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            orders_rows,
        )

        # 4. Seed 350 returns linked to the 350 Returned orders
        returns_rows = []
        for idx in sorted(returned_indices):
            order_id, total_amount, ordered_dt, category = order_meta[idx]
            if category == "Apparel":
                reason = rng.choices(RETURN_REASONS, weights=[0.12, 0.55, 0.10, 0.18, 0.05], k=1)[0]
            else:
                reason = rng.choices(RETURN_REASONS, weights=[0.32, 0.08, 0.22, 0.20, 0.18], k=1)[0]
            refund_status = rng.choices(REFUND_STATUSES, weights=REFUND_WEIGHTS, k=1)[0]
            refund_amount = 0.0 if refund_status == "Rejected" else round(total_amount * rng.choice([1.0, 1.0, 0.85]), 2)
            returned_dt = ordered_dt + timedelta(days=rng.randint(2, 14), hours=rng.randint(1, 12))
            if returned_dt > REFERENCE_END:
                returned_dt = REFERENCE_END
            returned_at = returned_dt.strftime("%Y-%m-%d %H:%M:%S")
            returns_rows.append((order_id, reason, refund_amount, refund_status, returned_at))

        conn.executemany(
            """
            INSERT INTO returns (order_id, reason, refund_amount, refund_status, returned_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            returns_rows,
        )

        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_path, db_path)
    return db_path


if __name__ == "__main__":
    target = seed_ecommerce_database(Path("data/ecommerce_demo.db"), force=True)
    print(f"Seeded E-Commerce Orders database at {target.resolve()}")
