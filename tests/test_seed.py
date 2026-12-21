import sqlite3
from pathlib import Path

from scripts.seed_ecommerce_db import seed_ecommerce_database


def test_seed_ecommerce_database_creates_expected_tables_and_row_counts(tmp_path: Path):
    db_path = tmp_path / "ecommerce_demo.db"
    result_path = seed_ecommerce_database(db_path)
    assert result_path == db_path
    assert db_path.exists()

    conn = sqlite3.connect(db_path)
    try:
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("customers", "products", "orders", "returns")
        }
        assert counts["customers"] == 200
        assert counts["products"] == 40
        assert counts["orders"] == 3000
        assert counts["returns"] == 350

        cols = {
            tbl: [row[1] for row in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
            for tbl in ("customers", "products", "orders", "returns")
        }
        assert cols["customers"] == [
            "id", "full_name", "email", "city", "state", "signup_date", "segment"
        ]
        assert cols["products"] == [
            "id", "sku", "name", "category", "unit_price", "cost_price", "stock_qty"
        ]
        assert cols["orders"] == [
            "id", "customer_id", "product_id", "quantity", "unit_price",
            "discount_amount", "total_amount", "payment_mode", "order_status", "ordered_at",
        ]
        assert cols["returns"] == [
            "id", "order_id", "reason", "refund_amount", "refund_status", "returned_at"
        ]

        orphan_orders = conn.execute(
            "SELECT COUNT(*) FROM orders o LEFT JOIN customers c ON c.id = o.customer_id WHERE c.id IS NULL"
        ).fetchone()[0]
        assert orphan_orders == 0

        orphan_returns = conn.execute(
            "SELECT COUNT(*) FROM returns r LEFT JOIN orders o ON o.id = r.order_id WHERE o.id IS NULL"
        ).fetchone()[0]
        assert orphan_returns == 0
    finally:
        conn.close()


def test_seed_ecommerce_database_is_deterministic(tmp_path: Path):
    db1 = seed_ecommerce_database(tmp_path / "ecom1.db")
    db2 = seed_ecommerce_database(tmp_path / "ecom2.db")

    conn1 = sqlite3.connect(db1)
    conn2 = sqlite3.connect(db2)
    try:
        cust1 = conn1.execute("SELECT full_name, email, segment FROM customers ORDER BY id").fetchall()
        cust2 = conn2.execute("SELECT full_name, email, segment FROM customers ORDER BY id").fetchall()
        assert cust1 == cust2

        ord1 = conn1.execute("SELECT customer_id, product_id, total_amount, payment_mode FROM orders ORDER BY id LIMIT 25").fetchall()
        ord2 = conn2.execute("SELECT customer_id, product_id, total_amount, payment_mode FROM orders ORDER BY id LIMIT 25").fetchall()
        assert ord1 == ord2
    finally:
        conn1.close()
        conn2.close()
