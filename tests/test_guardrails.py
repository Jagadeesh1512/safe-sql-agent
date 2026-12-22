import pytest
import sqlglot
from sqlglot import exp

from app.db.guardrails import SQLGuardrailError, validate_and_rewrite_sql


class TestValidQueries:
    def test_simple_select_gets_default_limit(self):
        rewritten = validate_and_rewrite_sql("SELECT id, unit_code FROM vehicles")
        parsed = sqlglot.parse_one(rewritten, read="sqlite")
        assert isinstance(parsed, exp.Select)
        assert "LIMIT 100" in rewritten.upper()

    def test_select_with_smaller_limit_preserves_limit(self):
        rewritten = validate_and_rewrite_sql("SELECT id FROM vehicles LIMIT 15")
        assert "LIMIT 15" in rewritten.upper()
        assert "LIMIT 100" not in rewritten.upper()

    def test_select_with_zero_limit_preserves_zero(self):
        rewritten = validate_and_rewrite_sql("SELECT id FROM vehicles LIMIT 0")
        assert "LIMIT 0" in rewritten.upper()

    def test_select_with_excessive_limit_is_clamped(self):
        rewritten = validate_and_rewrite_sql("SELECT id FROM vehicles LIMIT 5000")
        assert "LIMIT 100" in rewritten.upper()
        assert "5000" not in rewritten

    def test_select_with_negative_limit_is_clamped(self):
        rewritten = validate_and_rewrite_sql("SELECT id FROM vehicles LIMIT -1")
        assert "LIMIT 100" in rewritten.upper()

    def test_select_with_trailing_semicolon_and_comments_allowed(self):
        sql = """
        -- Fetch active vehicles
        SELECT id, unit_code
        FROM vehicles /* active fleet */
        WHERE status = 'active';
        """
        rewritten = validate_and_rewrite_sql(sql)
        parsed = sqlglot.parse_one(rewritten, read="sqlite")
        assert isinstance(parsed, exp.Select)
        assert "LIMIT 100" in rewritten.upper()

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 1; -- trailing line comment",
            "SELECT id FROM vehicles; /* trailing block comment */",
            "-- lead\nSELECT id FROM vehicles;\n-- tail",
        ],
    )
    def test_select_with_trailing_comment_after_semicolon_allowed(self, sql):
        rewritten = validate_and_rewrite_sql(sql)
        parsed = sqlglot.parse_one(rewritten, read="sqlite")
        assert isinstance(parsed, exp.Select)
        assert "LIMIT 100" in rewritten.upper()

    def test_with_cte_select_allowed_and_clamped(self):
        sql = """
        WITH vehicle_totals AS (
            SELECT vehicle_id, SUM(distance_km) AS total_km
            FROM trips
            GROUP BY vehicle_id
        )
        SELECT v.unit_code, vt.total_km
        FROM vehicles v
        JOIN vehicle_totals vt ON vt.vehicle_id = v.id
        ORDER BY vt.total_km DESC
        """
        rewritten = validate_and_rewrite_sql(sql)
        assert "WITH vehicle_totals" in rewritten
        assert "LIMIT 100" in rewritten.upper()

    def test_union_query_allowed_and_clamped(self):
        sql = """
        SELECT origin_hub AS hub FROM trips
        UNION
        SELECT destination_hub AS hub FROM trips
        """
        rewritten = validate_and_rewrite_sql(sql)
        parsed = sqlglot.parse_one(rewritten, read="sqlite")
        assert isinstance(parsed, (exp.Select, exp.Union))
        assert "LIMIT 100" in rewritten.upper()

    def test_subquery_with_large_inner_limit_clamps_outer_limit(self):
        sql = "SELECT * FROM (SELECT id FROM trips LIMIT 500) sub"
        rewritten = validate_and_rewrite_sql(sql)
        parsed = sqlglot.parse_one(rewritten, read="sqlite")
        limit_node = parsed.args.get("limit")
        assert limit_node is not None
        assert limit_node.expression.name == "100"

    def test_postgres_dialect_normalization(self):
        rewritten = validate_and_rewrite_sql(
            "SELECT id, unit_code FROM vehicles ORDER BY id",
            dialect="postgres",
            max_rows=50,
        )
        assert "LIMIT 50" in rewritten.upper()


class TestBlockedQueries:
    @pytest.mark.parametrize("sql", ["", "   ", "\n\t;  ", "-- only comment"])
    def test_empty_or_whitespace_rejected(self, sql):
        with pytest.raises(SQLGuardrailError):
            validate_and_rewrite_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT FROM WHERE ((( ))",
            "SELECT 1 /* unclosed comment",
            "SELECT 'unterminated string",
        ],
    )
    def test_unparseable_or_unterminated_sql_rejected(self, sql):
        with pytest.raises(SQLGuardrailError):
            validate_and_rewrite_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 1; DROP TABLE vehicles",
            "SELECT id FROM vehicles; SELECT id FROM trips",
            "SELECT 1; /* comment */ SELECT 2",
            "SELECT 1; DELETE FROM trips;",
        ],
    )
    def test_multi_statement_rejected(self, sql):
        with pytest.raises(SQLGuardrailError):
            validate_and_rewrite_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO vehicles (unit_code) VALUES ('TRK-999')",
            "UPDATE vehicles SET status = 'retired'",
            "DELETE FROM trips WHERE id = 1",
            "REPLACE INTO vehicles (id, unit_code) VALUES (1, 'X')",
            "DROP TABLE vehicles",
            "CREATE TABLE evil (id INT)",
            "ALTER TABLE vehicles ADD COLUMN hack TEXT",
            "PRAGMA table_info(vehicles)",
            "PRAGMA query_only = OFF",
            "ATTACH DATABASE '/tmp/pwn.db' AS pwn",
            "DETACH DATABASE pwn",
            "MERGE INTO vehicles v USING trips t ON v.id = t.vehicle_id WHEN MATCHED THEN DELETE",
            "SET search_path TO public",
            "USE fleet",
            "BEGIN TRANSACTION",
            "COMMIT",
            "ROLLBACK",
            "VACUUM",
            "REINDEX",
            "COPY vehicles TO '/tmp/out.csv'",
        ],
    )
    def test_write_ddl_and_control_statements_rejected(self, sql):
        with pytest.raises(SQLGuardrailError):
            validate_and_rewrite_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "/* harmless select */ DELETE FROM vehicles",
            "-- SELECT 1\nDROP TABLE trips",
            "WITH wiped AS (DELETE FROM trips RETURNING id) SELECT * FROM wiped",
            "WITH ins AS (INSERT INTO vehicles (unit_code) VALUES ('X') RETURNING id) SELECT * FROM ins",
        ],
    )
    def test_obfuscated_and_write_cte_attacks_rejected(self, sql):
        with pytest.raises(SQLGuardrailError):
            validate_and_rewrite_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT load_extension('/tmp/evil.so')",
            "SELECT writefile('/tmp/pwn.txt', 'hello')",
            "SELECT edit('foo', 'vi')",
            "SELECT fts3_tokenizer('simple')",
            "SELECT readfile('/etc/passwd')",
            "SELECT * FROM pragma_database_list",
            "SELECT * FROM pragma_table_info('vehicles')",
            "SELECT randomblob(1000000000)",
            "SELECT zeroblob(1000000000)",
            "SELECT pg_read_file('/etc/passwd')",
            "SELECT pg_sleep(10)",
            "SELECT nextval('vehicles_id_seq')",
        ],
    )
    def test_forbidden_functions_and_tvfs_rejected(self, sql):
        with pytest.raises(SQLGuardrailError):
            validate_and_rewrite_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM vehicles FOR UPDATE",
            "SELECT * INTO evil_table FROM vehicles",
        ],
    )
    def test_postgres_locking_and_select_into_rejected(self, sql):
        with pytest.raises(SQLGuardrailError):
            validate_and_rewrite_sql(sql, dialect="postgres")

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM owner_credentials",
            "SELECT username, password_hash FROM main.owner_credentials",
            "SELECT * FROM (SELECT * FROM owner_credentials) sub",
            "WITH creds AS (SELECT * FROM owner_credentials) SELECT * FROM creds",
            "SELECT * FROM user_credentials",
            "SELECT * FROM api_keys",
        ],
    )
    def test_blocked_sensitive_tables_rejected(self, sql):
        with pytest.raises(SQLGuardrailError, match="(?i)restricted|blocked|sensitive"):
            validate_and_rewrite_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT email AS contact FROM customers",
            "SELECT SUBSTR(mobile, 1, 4) AS area FROM customers",
            "SELECT c.phone_number FROM customers c",
            "SELECT full_name FROM customers ORDER BY email",
        ],
    )
    def test_hide_pii_blocks_explicit_and_aliased_pii_columns(self, sql):
        with pytest.raises(SQLGuardrailError, match="(?i)pii"):
            validate_and_rewrite_sql(sql, hide_pii=True)

    def test_hide_pii_still_allows_select_star_and_non_pii_queries(self):
        rewritten_star = validate_and_rewrite_sql("SELECT * FROM customers", hide_pii=True)
        assert "LIMIT 100" in rewritten_star.upper()
        rewritten_safe = validate_and_rewrite_sql(
            "SELECT full_name, city FROM customers", hide_pii=True
        )
        assert "LIMIT 100" in rewritten_safe.upper()
