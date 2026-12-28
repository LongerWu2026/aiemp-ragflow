"""Oracle-mode regressions without contacting any configured database."""
from unittest.mock import Mock

import pytest
from peewee import OperationalError

from api.db import db_models as models
from api.db.dameng_database import DamengDatabase

pytestmark = pytest.mark.skipif(not isinstance(models.DB, DamengDatabase), reason="run with DB_TYPE=dameng")


def test_extract_and_case_insensitive_sql():
    sql, _ = models.Document.select(models.DB.extract_date("year", models.Document.create_date)).sql()
    assert 'EXTRACT(YEAR FROM "t1"."create_date")' in sql
    sql, params = models.Document.select().where(models.Document.name.contains("A_b")).sql()
    assert 'LOWER("t1"."name") LIKE LOWER(?) ESCAPE ?' in sql
    assert params == [r"%A\_b%", "\\"]


def test_empty_list_predicate_and_subquery():
    sql, params = models.Tenant.select().where(models.Tenant.llm_id << ["", "x"]).sql()
    assert "IS NULL" in sql and params == ["x"]
    sql, params = models.Tenant.select().where(models.Tenant.llm_id.not_in(["x"])).sql()
    assert "IS NULL" in sql and params == ["x"]
    sql, params = models.Tenant.select().where(models.Tenant.llm_id.in_(models.LLM.select(models.LLM.llm_name))).sql()
    assert 'SELECT "t2"."llm_name"' in sql and params == []


def test_pk_requires_real_model_name():
    field = models.TenantLLM.llm_name
    assert not field.null
    with pytest.raises(ValueError, match="model name"):
        field.db_value("")
    assert field.db_value("actual-model") == "actual-model"


def test_duplicate_constraint_is_not_silently_accepted():
    from api.db.db_utils import _is_duplicate_key_error, _dameng_insert_or_update

    assert not _is_duplicate_key_error(Exception("[CODE:-6603]CHECK constraint"))
    dup = OperationalError("[CODE:-6602]unique constraint")
    model = Mock()
    model.__name__ = "Fake"
    model._meta.primary_key.name = "id"
    model._meta.primary_key.field_names = ["id"]
    model.insert.return_value.execute.side_effect = dup
    model.update.return_value.where.return_value.execute.return_value = 0
    model.select.return_value.where.return_value.exists.return_value = False
    with pytest.raises(OperationalError, match="6602"):
        _dameng_insert_or_update(model, [{"id": "x", "name": "abc"}], ["name"])


def test_lock_keeps_separate_connection_and_exact_identifier(monkeypatch):
    db = models.DB
    lock_conn, app_conn = Mock(), Mock()
    cur = lock_conn.cursor.return_value
    cur.fetchone.side_effect = [(1,), (1,), ("init_database_tables",)]
    monkeypatch.setattr(db, "_connect_lock", lambda: lock_conn, raising=False)
    monkeypatch.setattr(db, "connection", lambda: app_conn)
    lock = models.DamengDatabaseLock("init_database_tables", db=db)
    with lock:
        assert lock_conn.autoCommit is False
        app_conn.commit()
        lock_conn.rollback.assert_not_called()
    assert lock_conn.rollback.called and lock_conn.close.called
    assert any('"RAGFLOW_DB_LOCK"' in call.args[0] and 'FOR UPDATE' in call.args[0] for call in cur.execute.call_args_list)
    assert not app_conn.rollback.called


def test_connection_failure_codes_are_classified():
    from api.db.dameng_database import is_connection_error

    assert is_connection_error(OperationalError("[CODE:-70019]网络通讯失败"))
    assert not is_connection_error(OperationalError("[CODE:-6603]CHECK constraint"))
    assert not is_connection_error(OperationalError("[CODE:-2501]用户名或密码错误"))


def test_schema_reconciles_empty_fields_defaults_and_is_idempotent():
    from peewee import CharField, IntegerField, Model
    from api.db.dameng_database import DamengColumn
    from api.db.dameng_schema import migrate_model

    class Legacy(Model):
        id = CharField(primary_key=True)
        empty = CharField(null=True)
        counter = IntegerField(default=0)

        class Meta:
            database = models.DB
            table_name = "legacy"

    columns = {
        "id": DamengColumn("id", "VARCHAR", False, 255),
        "empty": DamengColumn("empty", "VARCHAR", False, 255),
    }
    events = []
    db = Mock()
    db.get_sql_context.side_effect = models.DB.get_sql_context
    db.get_schema_columns.side_effect = lambda _: list(columns.values())
    db.get_primary_keys.return_value = ["id"]
    db.get_indexes.return_value = []

    def execute(sql, params=None):
        events.append((sql, params))
        cursor = Mock()
        cursor.fetchone.return_value = (0,)
        if 'ADD COLUMN "counter"' in sql:
            columns["counter"] = DamengColumn("counter", "INTEGER", True, 4)
        elif '"counter" SET NOT NULL' in sql:
            columns["counter"] = DamengColumn("counter", "INTEGER", False, 4)
        elif '"empty" SET NULL' in sql:
            columns["empty"] = DamengColumn("empty", "VARCHAR", True, 255)
        return cursor

    db.execute_sql.side_effect = execute
    migrate_model(db, Legacy)
    assert any('"empty" SET NULL' in sql for sql, _ in events)
    assert any('ADD COLUMN "counter"' in sql for sql, _ in events)
    assert any('UPDATE' in sql and params == (0,) for sql, params in events)
    assert any('"counter" SET NOT NULL' in sql for sql, _ in events)
    events.clear()
    migrate_model(db, Legacy)
    assert not events


def test_schema_migration_failure_propagates():
    from peewee import CharField, Model
    from api.db.dameng_database import DamengColumn
    from api.db.dameng_schema import migrate_model

    class Legacy(Model):
        id = CharField(primary_key=True)
        value = CharField(null=True)

        class Meta:
            database = models.DB
            table_name = "legacy"

    db = Mock()
    db.get_sql_context.side_effect = models.DB.get_sql_context
    db.get_schema_columns.return_value = [DamengColumn("id", "VARCHAR", False, 255), DamengColumn("value", "VARCHAR", False, 255)]
    db.get_primary_keys.return_value = ["id"]
    db.execute_sql.side_effect = OperationalError("permission denied")
    with pytest.raises(RuntimeError, match="legacy.value"):
        migrate_model(db, Legacy)


def test_retry_only_safe_reads(monkeypatch):
    from api.db.dameng_database import PooledDamengDatabase

    db = models.RetryingPooledDamengDatabase("test", max_retries=1, retry_delay=0)
    error = OperationalError("[CODE:-70019]网络通讯失败")
    call = Mock(side_effect=[error, "result"])
    monkeypatch.setattr(PooledDamengDatabase, "execute_sql", call)
    discarded = Mock()
    monkeypatch.setattr(db, "_discard_connection", discarded)
    assert db.execute_sql("SELECT 1 FROM DUAL") == "result"
    assert call.call_count == 2 and discarded.call_count == 1
    call.reset_mock(side_effect=True)
    call.side_effect = error
    with pytest.raises(OperationalError):
        db.execute_sql("UPDATE t SET value=value+1")
    assert call.call_count == 1 and discarded.call_count == 2
    call.reset_mock()
    monkeypatch.setattr(db, "in_transaction", lambda: True)
    with pytest.raises(OperationalError):
        db.execute_sql("SELECT 1 FROM DUAL")
    assert call.call_count == 1 and discarded.call_count == 2
