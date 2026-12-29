import json
import sqlite3
import re
from unittest.mock import Mock

import pytest
from peewee import SQL

from api.db import db_models as models
from api.db.dameng_database import DamengDatabase


pytestmark = [
    pytest.mark.skipif(not isinstance(models.DB, DamengDatabase), reason="run with DB_TYPE=dameng"),
    pytest.mark.filterwarnings("ignore:pkg_resources is deprecated:UserWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning:rag.llm.embedding_model"),
]


class LocalLockCursor(sqlite3.Cursor):
    def execute(self, sql, params=()):
        if "ALL_TABLES" in sql:
            return super().execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (params[1],))
        sql = re.sub(r" FOR UPDATE( WAIT \d+| NOWAIT)?", "", sql)
        return super().execute(sql, params)


class LocalConnection(sqlite3.Connection):
    @property
    def autoCommit(self):
        return self.isolation_level is None

    @autoCommit.setter
    def autoCommit(self, enabled):
        self.isolation_level = None if enabled else "DEFERRED"


@pytest.fixture
def local_db(monkeypatch, tmp_path):
    db = models.DB
    path = tmp_path / "flow.db"
    monkeypatch.setattr(db, "_connect", lambda: sqlite3.connect(path, factory=LocalConnection, isolation_level=None))
    monkeypatch.setattr(db, "_close", lambda conn: conn.close())
    class LocalLockConnection(LocalConnection):
        def cursor(self):
            return super().cursor(factory=LocalLockCursor)
    monkeypatch.setattr(db, "_connect_lock", lambda: sqlite3.connect(path, factory=LocalLockConnection, isolation_level=None))
    original_execute_sql = db.execute_sql
    original_table_exists = db.table_exists

    def table_exists(table, schema=None):
        cursor = original_execute_sql(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (table,)
        )
        return cursor.fetchone()[0] > 0

    def execute_sql(sql, params=None, *args, **kwargs):
        if "ALL_TAB_COLUMNS" in sql:
            table = params[1]
            cursor = original_execute_sql(f'PRAGMA table_info("{table}")')
            rows = [(r[1], r[2], "Y" if not r[3] else "N", r[4]) for r in cursor.fetchall()]
            result = Mock()
            result.fetchall.return_value = rows
            return result
        if "ALL_CONSTRAINTS" in sql:
            result = Mock()
            result.fetchall.return_value = []
            return result
        if "ALL_TABLES" in sql:
            if "TABLE_NAME = ?" in sql:
                cursor = original_execute_sql(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (params[1],)
                )
            else:
                cursor = original_execute_sql("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            return cursor
        sql = re.sub(r" FOR UPDATE( WAIT \d+| NOWAIT)?", "", sql)
        return original_execute_sql(sql, params, *args, **kwargs)

    monkeypatch.setattr(db, "table_exists", table_exists)
    monkeypatch.setattr(db, "execute_sql", execute_sql)
    db._sqlite_execute_sql = original_execute_sql
    db._sqlite_table_exists = table_exists
    with db.connection_context():
        for model in (models.User, models.Tenant, models.UserTenant, models.TenantLLM, models.File,
                      models.SystemSettings, models.SyncLogs, models.Task, models.Document, models.Knowledgebase,
                      models.Connector, models.Connector2Kb):
            model.create_table(safe=False)
    yield db
    if not db.is_closed():
        db.close()


def test_task_upsert_preserves_json_queue_payload(local_db):
    from api.db.db_utils import bulk_insert_into_db

    for priority in (0, 1):
        task = {"id": "task", "doc_id": "doc", "priority": priority}
        bulk_insert_into_db(models.Task, [task], replace_on_conflict=True)
        assert json.loads(json.dumps(task))["priority"] == priority
        assert models.Task.get_by_id("task").priority == priority


def test_settings_and_sync_defaults(local_db):
    from api.db.init_data import init_table

    init_table()
    init_table()
    assert models.SystemSettings.get_by_id("mail.server").value == ""
    assert models.SystemSettings.get_by_id("enable_whitelist").value == "true"
    models.SyncLogs.create(id="sync", connector_id="source", kb_id="kb", status="1")
    assert models.SyncLogs.get_by_id("sync").error_msg == ""
    models.Task.create(id="task", doc_id="doc", from_page=0, to_page=1)
    assert models.Task.get_by_id("task").task_type == ""


def test_create_account_and_rollback(local_db, monkeypatch):
    from api.db.joint_services import user_account_service as accounts

    for key in ("CHAT_MDL", "EMBEDDING_MDL", "ASR_MDL", "IMAGE2TEXT_MDL", "RERANK_MDL"):
        monkeypatch.setattr(accounts.settings, key, "")
    monkeypatch.setattr(accounts.settings, "PARSERS", "naive:General")
    monkeypatch.setattr(accounts, "get_init_tenant_llm", lambda uid: [
        {"tenant_id": uid, "llm_factory": "test", "llm_name": "demo"}
    ])
    monkeypatch.setattr(accounts.settings, "docStoreConn", Mock())
    user = {"nickname": "test", "email": "test@example.org", "password": "test"}
    assert accounts.create_new_user(user)["success"]
    assert models.Tenant.get_by_id(user["id"]).llm_id == ""
    assert models.TenantLLM.get().llm_name == "demo"
    assert models.UserTenant.get().user_id == user["id"]
    assert models.File.get(models.File.tenant_id == user["id"]).source_type == ""
    with pytest.raises(RuntimeError):
        with local_db.transaction():
            accounts.TenantService.insert(id="failed", parser_ids="naive")
            raise RuntimeError("abort")
    assert not models.Tenant.select().where(models.Tenant.id == "failed").exists()


def test_metadata_sync(local_db, monkeypatch):
    from api.db.services.connector_service import SyncLogsService
    from api.db.services.file_service import FileService

    store = Mock()
    monkeypatch.setattr(models.settings, "docStoreConn", store)
    monkeypatch.setattr(models.settings, "DOC_ENGINE_INFINITY", False)
    models.Knowledgebase.create(id="kb", tenant_id="tenant", created_by="user", name="docs", embd_id="")
    models.Document.create(id="doc", kb_id="kb", created_by="user", parser_id="naive", type="txt", suffix="")
    doc = {"id": "doc", "name": "notes.txt"}
    monkeypatch.setattr(FileService, "upload_document", lambda *args: ([], [(doc, b"")]))
    docs = [dict(id="doc", semantic_identifier="notes", extension=".txt", blob=b"", metadata={"tag": "test"})]
    assert SyncLogsService.duplicate_and_parse({}, docs, "tenant", "local", False) == ([], ["doc"])
    assert store.es.update.call_args.kwargs["id"] == "doc"
    doc["id"] = "missing"
    errors, _ = SyncLogsService.duplicate_and_parse({}, docs, "tenant", "local", False)
    assert errors == ["Metadata sync failed for document missing"]
    from api.db.services.doc_metadata_service import DocMetadataService

    monkeypatch.setattr(DocMetadataService, "_search_metadata", Mock(return_value=[]))
    updates = [{"key": "tag", "value": "test"}]
    assert DocMetadataService.batch_update_metadata("kb", ["doc", "missing"], updates) == 1


def test_oracle_empty_predicates(local_db):
    models.Tenant.create(id="empty", parser_ids="naive", llm_id="")
    models.Tenant.create(id="configured", parser_ids="naive", llm_id="chat")
    assert [row.id for row in models.Tenant.query(llm_id="")] == ["empty"]
    assert models.Tenant.get(models.Tenant.llm_id != "").id == "configured"
    assert models.Tenant.get(models.Tenant.llm_id == "chat").id == "configured"
    assert {row.id for row in models.Tenant.select().where(models.Tenant.llm_id.in_(["", "chat"]))} == {"empty", "configured"}
    assert [row.id for row in models.Tenant.select().where(models.Tenant.llm_id.in_([""]))] == ["empty"]
    assert [row.id for row in models.Tenant.select().where(models.Tenant.llm_id.not_in(["", "chat"]))] == []
    assert [row.id for row in models.Tenant.select().where(models.Tenant.llm_id.not_in(["chat"]))] == ["empty"]


def test_default_admin_on_empty_schema(local_db, monkeypatch):
    from admin.server import auth
    from api.db.services import llm_service

    for key in ("CHAT_MDL", "EMBEDDING_MDL", "ASR_MDL", "IMAGE2TEXT_MDL", "RERANK_MDL"):
        monkeypatch.setattr(auth.settings, key, "")
    monkeypatch.setattr(auth.settings, "PARSERS", "naive:General")
    monkeypatch.setattr(llm_service, "get_init_tenant_llm", lambda uid: [])
    ddl = models.User._schema._create_table().query()[0]
    query, _ = models.User.select().where(models.User.is_superuser == True).sql()
    assert '"is_superuser"' in ddl and '"t1"."is_superuser"' in query

    with monkeypatch.context() as patch:
        patch.setattr(auth.UserTenantService, "insert", Mock(side_effect=RuntimeError("abort")))
        with pytest.raises(RuntimeError, match="abort"):
            auth.init_default_admin()
    assert models.User.select().count() == models.Tenant.select().count() == 0

    auth.init_default_admin()
    auth.init_default_admin()
    assert models.User.select().count() == models.Tenant.select().count() == models.UserTenant.select().count() == 1
    user = models.User.get()
    tenant = models.Tenant.get()
    relation = models.UserTenant.get()
    assert user.is_superuser and user.id == tenant.id == relation.user_id == relation.tenant_id
    assert relation.role == "owner"
    assert tenant.llm_id == tenant.embd_id == tenant.asr_id == tenant.img2txt_id == tenant.rerank_id == ""


def test_sql_generation_uses_dameng_dialect():
    sql, _ = models.Tenant.select().where(models.Tenant.name.contains("abc")).sql()
    assert "LIKE" in sql and "ILIKE" not in sql
    sql, params = models.Tenant.select().where(models.Tenant.llm_id.in_(["", "chat"])).sql()
    assert "IS NULL" in sql and " IN (" in sql and params == ["chat"]
    sql, params = models.Tenant.select().where(models.Tenant.llm_id.not_in(["", "chat"])).sql()
    assert "IS NOT NULL" in sql and "NOT IN (" in sql and params == ["chat"]
    db = models.DB
    sql, _ = models.Document.select(db.extract_date("year", models.Document.create_date)).sql()
    assert "EXTRACT(YEAR FROM" in sql
    sql, _ = models.Document.select(db.truncate_date("day", models.Document.create_date)).sql()
    assert "TRUNC(" in sql and "'DD'" in sql
    sql, _ = models.Document.select(db.truncate_date("month", models.Document.create_date)).sql()
    assert "'MONTH'" in sql


def test_table_exists_requires_exact_name(monkeypatch):
    db = models.DB
    cursor = Mock()
    cursor.fetchone.return_value = (0,)
    calls = []

    def execute_sql(sql, params=None, *args, **kwargs):
        calls.append((sql, params))
        return cursor

    monkeypatch.setattr(db, "execute_sql", execute_sql)
    assert db.table_exists("file") is False
    sql, params = calls[0]
    assert "TABLE_NAME = ?" in sql
    assert params == (db._owner(), "file")


def test_duplicate_key_detection_is_precise():
    from api.db.db_utils import _is_duplicate_key_error

    assert not _is_duplicate_key_error(Exception("[CODE:-6609]violate not null constraint on [llm_id]"))
    assert not _is_duplicate_key_error(Exception("[CODE:-2207]Member access unresolved"))
    assert _is_duplicate_key_error(Exception("[CODE:-6602]violate unique constraint"))
    assert _is_duplicate_key_error(Exception("Duplicate entry 'x' for key 'PRIMARY'"))
    assert _is_duplicate_key_error(Exception("违反唯一性约束"))


def test_fresh_schema_skips_migrations(local_db, monkeypatch):
    import inspect

    db = models.DB
    # Drop fixture tables so this run starts from a truly empty schema.
    for _, obj in inspect.getmembers(models, inspect.isclass):
        if obj is not models.DataBaseModel and issubclass(obj, models.DataBaseModel):
            db._sqlite_execute_sql(f'DROP TABLE IF EXISTS "{obj._meta.table_name}"')
    monkeypatch.setattr(models, "migrate_db", Mock(side_effect=AssertionError("must skip migrations on fresh schema")))
    models.init_database_tables()
    for _, obj in inspect.getmembers(models, inspect.isclass):
        if obj is not models.DataBaseModel and issubclass(obj, models.DataBaseModel):
            assert db._sqlite_table_exists(obj._meta.table_name), obj.__name__


def test_partial_schema_still_migrates(local_db, monkeypatch):
    migrate = Mock()
    monkeypatch.setattr(models, "migrate_db", migrate)
    # Fixture already created some tables: an existing schema must keep the
    # historical migration path.
    models.init_database_tables()
    migrate.assert_called_once()


def test_add_column_short_circuits_existing(local_db, monkeypatch):
    calls = []
    monkeypatch.setattr(models, "migrate", lambda *a: calls.append(a))
    models.alter_db_add_column(Mock(), "file", "source_type", models.CharField(max_length=128, null=True))
    assert calls == []
    models.alter_db_add_column(Mock(), "file", "brand_new_column", models.CharField(max_length=16, null=True))
    assert len(calls) == 1


def test_sync_tasks_listing(local_db, monkeypatch):
    from api.db.services.connector_service import SyncLogsService
    from api.db import InputType
    from common.constants import TaskStatus

    monkeypatch.setenv("DB_TYPE", "dameng")
    models.Connector.create(id="c1", tenant_id="t", name="src", source="s3", input_type=InputType.POLL,
                            config={"bucket": "b"}, refresh_freq=1, status=TaskStatus.SCHEDULE)
    models.Connector2Kb.create(id="link1", connector_id="c1", kb_id="kb", auto_parse="1")
    models.Connector2Kb.create(id="link2", connector_id="c1", kb_id="kb", auto_parse="1")
    models.Connector.create(id="c2", tenant_id="t", name="other", source="s3", input_type=InputType.POLL,
                            config={"bucket": "other"}, refresh_freq=1, status=TaskStatus.SCHEDULE)
    models.Connector2Kb.create(id="other-link", connector_id="c2", kb_id="kb", auto_parse="0")
    models.Knowledgebase.create(id="kb", tenant_id="t", created_by="u", name="docs", embd_id="")
    models.SyncLogs.create(id="s1", connector_id="c1", kb_id="kb", status=TaskStatus.SCHEDULE)
    models.SyncLogs.create(id="s2", connector_id="c1", kb_id="kb", status=TaskStatus.SCHEDULE)

    # SQLite cannot run DaMeng's DATEADD; neutralize only the cutoff expression.
    monkeypatch.setattr("api.db.services.connector_service.fn.DATEADD", lambda *a: SQL("datetime('now', 'localtime', '+1 hour')"))
    rows, total = SyncLogsService.list_sync_tasks()
    assert total == 2 and len(rows) == 2
    assert {r["id"] for r in rows} == {"s1", "s2"}
    assert all(r["config"] == {"bucket": "b"} and r["auto_parse"] == "1" for r in rows)
    by_connector, count = SyncLogsService.list_sync_tasks(connector_id="c1", page_number=1, items_per_page=1)
    assert count == 2 and len(by_connector) == 1 and by_connector[0]["auto_parse"] == "1"
    page, total = SyncLogsService.list_sync_tasks(page_number=1, items_per_page=1)
    assert total == 2 and len(page) == 1


def test_startup_lock_reused_on_second_init(local_db, monkeypatch):
    db = models.DB
    migrate = Mock()
    monkeypatch.setattr(models, "migrate_db", migrate)
    models.init_database_tables()
    models.init_database_tables()
    assert db._sqlite_table_exists("RAGFLOW_DB_LOCK")
    assert not db._sqlite_table_exists("ragflow_db_lock")
    assert migrate.call_count == 2


def test_large_payload_roundtrip_and_nested_transactions(local_db):
    db = models.DB
    payload = "测试" * 40000
    with db.atomic():
        models.SyncLogs.create(id="big", connector_id="c", kb_id="kb", status="1", full_exception_trace=payload)
        with pytest.raises(RuntimeError):
            with db.atomic():
                models.SyncLogs.create(id="rolled-back", connector_id="c", kb_id="kb", status="1")
                raise RuntimeError("undo nested")
        models.Connector.create(id="huge-config", tenant_id="t", source="s3", name="s", input_type="poll", config={"text": payload})
    assert models.SyncLogs.get_by_id("big").full_exception_trace == payload
    assert models.Connector.get_by_id("huge-config").config == {"text": payload}
    assert not models.SyncLogs.select().where(models.SyncLogs.id == "rolled-back").exists()
