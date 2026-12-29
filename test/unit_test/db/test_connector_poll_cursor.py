"""Connector cursor regressions against an isolated in-memory Peewee model."""
from datetime import datetime, timedelta, timezone

import pytest
from peewee import SqliteDatabase

from api.db import db_models as models

pytestmark = [
    pytest.mark.filterwarnings("ignore:pkg_resources is deprecated:UserWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning:rag.llm.embedding_model"),
]


@pytest.fixture
def service():
    from api.db.services.connector_service import SyncLogsService
    return SyncLogsService


@pytest.fixture
def sync_db():
    db = SqliteDatabase(":memory:")
    # Model the original SQL string comparison; null propagation matches MySQL.
    db.register_function(lambda a, b: min(a, b) if a is not None and b is not None else None, "LEAST", 2)
    db.register_function(lambda a, b: max(a, b) if a is not None and b is not None else None, "GREATEST", 2)
    with db.bind_ctx([models.SyncLogs]), db.connection_context():
        models.SyncLogs.create_table()
        yield db


def seed(sync_db, start=None, end=None):
    models.SyncLogs.create(id="sync", connector_id="source", kb_id="kb", status="1")
    sync_db.execute_sql('UPDATE "sync_logs" SET "poll_range_start" = ?, "poll_range_end" = ? WHERE "id" = ?', (start, end, "sync"))


def test_update_legacy_mixed_offsets_comparing_instants(sync_db, service):
    seed(sync_db, "2026-01-01T03:00:00+08:00", "2025-12-31T22:30:00-03:00")
    # Legacy start=2025-12-31 19:00 UTC; legacy end=2026-01-01 01:30 UTC.
    service.increase_docs(
        "sync",
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
        2,
    )
    row = models.SyncLogs.get_by_id("sync")
    assert row.poll_range_start == datetime(2025, 12, 31, 19, tzinfo=timezone.utc)
    assert row.poll_range_end == datetime(2026, 1, 1, 1, 30, tzinfo=timezone.utc)
    assert row.new_docs_indexed == row.total_docs_indexed == 2
    assert sync_db.execute_sql('SELECT "poll_range_start", "poll_range_end" FROM "sync_logs"').fetchone() == (
        "2025-12-31T19:00:00.000000+00:00", "2026-01-01T01:30:00.000000+00:00"
    )


def test_null_bounds_and_naive_or_offset_updates(sync_db, service):
    seed(sync_db)
    service.increase_docs(
        "sync",
        datetime(2026, 1, 1, 4),
        datetime(2026, 1, 1, 8, 30, 0, 123456, tzinfo=timezone(timedelta(hours=2))),
        3,
    )
    service.increase_docs("sync", None, None, 1)
    row = models.SyncLogs.get_by_id("sync")
    assert row.poll_range_start == datetime(2026, 1, 1, 4, tzinfo=timezone.utc)
    assert row.poll_range_end == datetime(2026, 1, 1, 6, 30, 0, 123456, tzinfo=timezone.utc)
    assert row.new_docs_indexed == row.total_docs_indexed == 4


def test_failed_legacy_cursor_parse_rolls_back_counter_update(sync_db, service):
    seed(sync_db, "invalid", None)
    with pytest.raises(ValueError):
        service.increase_docs(
            "sync", datetime(2026, 1, 1, tzinfo=timezone.utc), None, 2,
        )
    # Malformed historical cursors must not be silently advanced.
    assert sync_db.execute_sql('SELECT "new_docs_indexed", "total_docs_indexed", "poll_range_start" FROM "sync_logs"').fetchone() == (
        0, 0, "invalid",
    )


def test_concurrent_updates_preserve_counters_and_extreme_bounds(tmp_path, service):
    from concurrent.futures import ThreadPoolExecutor

    db = SqliteDatabase(tmp_path / "sync.sqlite3", timeout=15)
    with db.bind_ctx([models.SyncLogs]), db.connection_context():
        models.SyncLogs.create_table()
        seed(db)
        origin = datetime(2026, 1, 1, tzinfo=timezone.utc)

        def update(i):
            with db.connection_context():
                stamp = origin + timedelta(minutes=i)
                service.increase_docs("sync", stamp, stamp, 1, "x", 1)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(update, range(16)))
        row = models.SyncLogs.get_by_id("sync")
        assert row.new_docs_indexed == row.total_docs_indexed == row.error_count == 16
        assert row.poll_range_start == origin
        assert row.poll_range_end == origin + timedelta(minutes=15)
        assert row.error_msg == "x" * 16


def test_nullable_sync_exception_log_appends_preserving_message(sync_db, service):
    seed(sync_db)
    sync_db.execute_sql('UPDATE "sync_logs" SET "full_exception_trace" = NULL')
    for part in ("first", " second"):
        models.SyncLogs.update(
            full_exception_trace=service._append_log(models.SyncLogs.full_exception_trace, part),
        ).where(models.SyncLogs.id == "sync").execute()
    assert models.SyncLogs.get_by_id("sync").full_exception_trace == "first second"


@pytest.mark.parametrize("database_class,expected", [
    ("mysql", "CONCAT(COALESCE("),
    ("dameng", " || "),
])
def test_log_append_uses_database_specific_sql(service, database_class, expected):
    from peewee import MySQLDatabase
    from api.db.dameng_database import DamengDatabase

    db = MySQLDatabase("unused") if database_class == "mysql" else DamengDatabase("unused")
    with db.bind_ctx([models.SyncLogs]):
        sql, params = models.SyncLogs.update(
            full_exception_trace=service._append_log(models.SyncLogs.full_exception_trace, "failure")
        ).sql()
    assert expected in sql
    assert params[-1] == "failure"


def test_worker_mixed_naive_and_aware_document_updates(sync_db, service, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import Mock
    from rag.svr.sync_data_source import SyncBase, KnowledgebaseService

    seed(sync_db)
    offset = timezone(timedelta(hours=8))
    docs = [
        SimpleNamespace(id="a", doc_updated_at=datetime(2026, 1, 1, 0), semantic_identifier="a", extension=".txt", size_bytes=1, blob=b"a", metadata=None),
        SimpleNamespace(id="b", doc_updated_at=datetime(2026, 1, 1, 7, tzinfo=offset), semantic_identifier="b", extension=".txt", size_bytes=1, blob=b"b", metadata=None),
        SimpleNamespace(id="c", doc_updated_at=datetime(2026, 1, 1, 10, tzinfo=offset), semantic_identifier="c", extension=".txt", size_bytes=1, blob=b"c", metadata=None),
    ]

    class LocalSource(SyncBase):
        SOURCE_NAME = "fixture"

        async def _generate(self, task):
            assert task["poll_range_start"] == datetime(2025, 12, 31, 20, tzinfo=timezone.utc)
            return iter([docs])

    monkeypatch.setattr(KnowledgebaseService, "get_by_id", lambda _: (True, object()))
    monkeypatch.setattr(service, "duplicate_and_parse", lambda *args: ([], ["doc"]))
    done = Mock()
    monkeypatch.setattr(service, "done", done)
    task = {
        "id": "sync",
        "kb_id": "kb",
        "connector_id": "source",
        "tenant_id": "tenant",
        "auto_parse": True,
        "poll_range_start": datetime(2025, 12, 31, 20),
    }
    asyncio.run(LocalSource({})._run_task_logic(task))
    assert task["poll_range_start"] == datetime(2026, 1, 1, 2, tzinfo=timezone.utc)
    row = models.SyncLogs.get_by_id("sync")
    assert row.poll_range_start == datetime(2025, 12, 31, 23, tzinfo=timezone.utc)
    assert row.poll_range_end == task["poll_range_start"]
    assert row.total_docs_indexed == 3
    done.assert_called_once_with("sync", "source")


def test_dm_adapter_cursor_parameters_and_rollback(monkeypatch, service):
    """Compile and run the actual DamengDatabase SQL path via local SQLite."""
    import sqlite3
    from api.db.dameng_database import DamengDatabase

    if not isinstance(models.DB, DamengDatabase):
        pytest.skip("run the Dameng Oracle empty-string model configuration")
    db = DamengDatabase("unused")

    class LocalConnection(sqlite3.Connection):
        @property
        def autoCommit(self):
            return self.isolation_level is None

        @autoCommit.setter
        def autoCommit(self, value):
            self.isolation_level = None if value else "DEFERRED"

    monkeypatch.setattr(db, "_connect", lambda: sqlite3.connect(":memory:", factory=LocalConnection, isolation_level=None))
    queries = []
    execute_sql = db.execute_sql

    def record(sql, params=None, *args, **kwargs):
        queries.append((sql, params))
        bound = [None if value == "" else value for value in params or []]
        return execute_sql(sql, bound, *args, **kwargs)

    monkeypatch.setattr(db, "execute_sql", record)
    with db.bind_ctx([models.SyncLogs]), db.connection_context():
        models.SyncLogs.create_table()
        seed(db, "2026-01-01T03:00:00+08:00")
        models.SyncLogs.update(error_msg="existing").where(models.SyncLogs.id == "sync").execute()
        queries.clear()
        service.increase_docs("sync", datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 2, tzinfo=timezone.utc), 1, "!")
        cursor_updates = [(sql, params) for sql, params in queries if sql.startswith('UPDATE') and '"poll_range_start"' in sql]
        assert len(cursor_updates) == 1
        sql, params = cursor_updates[0]
        assert "LEAST" not in sql and "GREATEST" not in sql and "COALESCE" not in sql
        assert params[-3:] == ["2025-12-31T19:00:00.000000+00:00", "2026-01-02T00:00:00.000000+00:00", "sync"]
        assert models.SyncLogs.get_by_id("sync").new_docs_indexed == 1
        assert models.SyncLogs.get_by_id("sync").error_msg == "existing!"

        db.execute_sql('UPDATE "sync_logs" SET "poll_range_start" = ?', ("invalid",))
        with pytest.raises(ValueError):
            service.increase_docs("sync", None, None, 99, "?")
        assert db.connection().autoCommit
        assert db.execute_sql('SELECT "new_docs_indexed", "error_msg" FROM "sync_logs"').fetchone() == (1, "existing!")
