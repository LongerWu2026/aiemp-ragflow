"""Dameng Oracle-mode migration regression tests; no configured DB access."""
import sqlite3
from unittest.mock import Mock

import pytest
from peewee import CharField, IndexMetadata, Model, OperationalError

from api.db.dameng_database import DamengColumn, DamengDatabase, quote_identifier
from api.db.dameng_schema import _compatible, _default_literal, migrate_model


def test_nullable_default_ddl_is_recoverable_and_preserves_explicit_nulls():
    dialect = DamengDatabase("offline")

    class Legacy(Model):
        id = CharField(primary_key=True, max_length=32)
        state = CharField(max_length=16, null=True, default="O'Brien")

        class Meta:
            database = dialect
            table_name = "legacy"

    # SQLite's single-DDL ADD DEFAULT is a surrogate for DM's documented
    # behavior; it does not establish that a specific DM8 version accepts DDL.
    with sqlite3.connect(":memory:", isolation_level=None) as conn:
        conn.execute('CREATE TABLE "legacy" ("id" VARCHAR(32) NOT NULL PRIMARY KEY)')
        conn.execute('INSERT INTO "legacy" VALUES (\'existing\')')
        db = Mock()
        db.get_sql_context.side_effect = dialect.get_sql_context
        db.get_primary_keys.return_value = ["id"]
        db.get_indexes.return_value = []

        def columns(_):
            return [DamengColumn(name, column_type.split("(")[0], not bool(notnull),
                                 int(column_type.split("(")[1].rstrip(")")))
                    for _, name, column_type, notnull, _, _ in conn.execute('PRAGMA table_info("legacy")')]

        db.get_schema_columns.side_effect = columns
        calls = []

        def execute(sql, params=()):
            calls.append(sql)
            cursor = conn.execute(sql, params)
            if sql.startswith("ALTER"):
                cursor.close()
                # Failure after the independently committed DDL.
                raise OperationalError("simulated disconnect after DDL")
            return cursor

        db.execute_sql.side_effect = execute
        with pytest.raises(RuntimeError, match="legacy.state"):
            migrate_model(db, Legacy)
        assert calls == ['ALTER TABLE "legacy" ADD COLUMN "state" VARCHAR(16) DEFAULT \'O\'\'Brien\' NULL']
        assert conn.execute('SELECT state FROM legacy').fetchone() == ("O'Brien",)

        conn.execute('INSERT INTO legacy VALUES (\'intentional-null\', NULL)')
        calls.clear()
        migrate_model(db, Legacy)
        assert not calls
        assert dict(conn.execute('SELECT id, state FROM legacy')) == {
            "existing": "O'Brien", "intentional-null": None,
        }


def test_default_literal_types():
    assert _default_literal(False) == "0"
    assert _default_literal(True) == "1"
    assert _default_literal(10) == "10"
    assert _default_literal(0.25) == "0.25"
    assert _default_literal("{'k': 'v'}") == "'{''k'': ''v''}'"
    with pytest.raises(ValueError):
        _default_literal(float("nan"))
    with pytest.raises(ValueError):
        _default_literal([])


@pytest.mark.parametrize("data_type,precision,scale,expected_type,compatible", [
    ("NUMBER", 10, 0, "INTEGER", True),
    ("NUMBER", 19, 0, "BIGINT", True),
    ("DECIMAL", 38, 0, "BIGINT", True),
    ("NUMERIC", 18, 0, "BIGINT", False),
    ("NUMBER", 20, 2, "BIGINT", False),
    ("NUMBER", 20, -1, "BIGINT", False),
    ("NUMBER", None, 0, "INTEGER", False),
    ("NUMBER", 19, None, "BIGINT", False),
    ("NUMBER", 9, 0, "INTEGER", False),
    ("NUMBER", 1, 0, "BIT", False),
])
def test_number_metadata_requires_integral_sufficient_capacity(
    data_type, precision, scale, expected_type, compatible,
):
    col = DamengColumn("value", data_type, False, 22, precision, scale)
    assert _compatible(col, expected_type) is compatible


def test_schema_metadata_and_quoted_owner_are_exact(monkeypatch):
    db = DamengDatabase("offline", schema='"MixedCase"')
    cursor = Mock()
    cursor.fetchall.return_value = [("id", "NUMBER", "N", 22, 19, 0)]
    execute = Mock(return_value=cursor)
    monkeypatch.setattr(db, "execute_sql", execute)

    col = db.get_schema_columns("legacy")[0]
    assert (col.precision, col.scale) == (19, 0)
    sql, params = execute.call_args.args
    assert "DATA_PRECISION, DATA_SCALE" in sql
    assert params == ("MixedCase", "legacy")
    assert cursor.close.called
    assert db._owner("Unquoted") == "UNQUOTED"

    for invalid in ['bad-name', '"bad name"', '"unbalanced', 'Bad\n', '"x";DROP TABLE users;--']:
        with pytest.raises(OperationalError, match="Invalid DaMeng identifier"):
            db._owner(invalid)
    with pytest.raises(OperationalError):
        quote_identifier("abc\n")


def test_removes_only_known_generated_nonunique_credential_indexes():
    dialect = DamengDatabase("offline")

    class Langfuse(Model):
        id = CharField(primary_key=True, max_length=32)
        secret_key = CharField(max_length=2048)
        public_key = CharField(max_length=2048)

        class Meta:
            database = dialect
            table_name = "tenant_langfuse"

    db = Mock()
    db.get_sql_context.side_effect = dialect.get_sql_context
    db.get_primary_keys.return_value = ["id"]
    db.get_schema_columns.return_value = [
        DamengColumn("id", "VARCHAR", False, 32),
        DamengColumn("secret_key", "VARCHAR", False, 2048),
        DamengColumn("public_key", "VARCHAR", False, 2048),
    ]
    indexes = [
        IndexMetadata("tenantlangfuse_secret_key", None, ["secret_key"], False, "tenant_langfuse"),
        IndexMetadata("tenantlangfuse_public_key", None, ["public_key"], True, "tenant_langfuse"),
        IndexMetadata("custom_secret_key", None, ["secret_key"], False, "tenant_langfuse"),
        IndexMetadata("custom_composite", None, ["secret_key", "public_key"], False, "tenant_langfuse"),
    ]
    db.get_indexes.side_effect = lambda _: list(indexes)

    def execute(sql):
        assert sql == 'DROP INDEX "tenantlangfuse_secret_key"'
        indexes.pop(0)

    db.execute_sql.side_effect = execute
    migrate_model(db, Langfuse)
    db.execute_sql.assert_called_once()
    db.execute_sql.reset_mock()
    migrate_model(db, Langfuse)
    db.execute_sql.assert_not_called()


def test_langfuse_model_credential_indexes_match_actual_engine():
    from api.db.db_models import DB, TenantLangfuse

    expected = not isinstance(DB, DamengDatabase)
    assert TenantLangfuse.secret_key.index is expected
    assert TenantLangfuse.public_key.index is expected
    assert TenantLangfuse.host.index is True
