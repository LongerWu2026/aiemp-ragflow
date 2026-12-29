"""Runtime empty-string/NULL regressions. No configured database is contacted."""
from contextlib import nullcontext
import asyncio
import json
from datetime import datetime
import sqlite3
import time
from unittest.mock import Mock

import pytest
from playhouse.pool import PoolConnection

from api.db import db_models as models
from api.db.dameng_database import DamengDatabase


pytestmark = [pytest.mark.filterwarnings("ignore:pkg_resources is deprecated:UserWarning"),
              pytest.mark.filterwarnings("ignore::FutureWarning:rag.llm.embedding_model")]

is_dm = isinstance(models.DB, DamengDatabase)
requires_dm = pytest.mark.skipif(not is_dm, reason="requires DB_TYPE=dameng")


class _Connection(sqlite3.Connection):
    @property
    def autoCommit(self):
        return self.isolation_level is None

    @autoCommit.setter
    def autoCommit(self, value):
        self.isolation_level = None if value else "DEFERRED"


@pytest.fixture
def oracle_empty_db(monkeypatch, tmp_path):
    """Run the real service and ORM over SQLite with DM scalar empty bindings.

    This verifies storage/reader/business behavior, not DM engine SQL or DDL.
    """
    db = models.DB
    path = tmp_path / "runtime.sqlite"

    def connect():
        conn = sqlite3.connect(path, factory=_Connection, isolation_level=None)
        conn.create_function("TRUNC", 2, lambda value, _: value[:10] if value else None)
        return conn

    monkeypatch.setattr(db, "_connect", connect)
    monkeypatch.setattr(db, "_close", lambda c: c.close())
    monkeypatch.setattr(db, "lock", lambda *a, **kw: nullcontext())
    execute = db.execute_sql

    def execute_sql(sql, params=None, *args, **kwargs):
        if params is not None:
            params = [None if isinstance(p, str) and p == "" else p for p in params]
        # DM's || treats NULL as an empty string. SQLite's doesn't, so
        # get_task's SQL concatenation is validated separately by compilation.
        return execute(sql, params, *args, **kwargs)

    monkeypatch.setattr(db, "execute_sql", execute_sql)
    monkeypatch.setattr(db, "table_exists", lambda table, schema=None: bool(
        execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
    ))
    with db.connection_context():
        for model in (
            models.Task, models.Document, models.PipelineOperationLog,
            models.API4Conversation, models.Conversation, models.Dialog, models.UserCanvas, models.User,
        ):
            model.create_table(safe=False)
        yield db


def test_log_and_anonymous_field_contract_preserves_mysql_nullability():
    for field in (models.Task.progress_msg, models.Document.progress_msg, models.PipelineOperationLog.progress_msg,
                  models.Task.digest, models.Task.chunk_ids, models.SyncLogs.full_exception_trace):
        assert field.null
        assert field.default == ""
        assert field.python_value(None) == ("" if is_dm else None)
        assert field.db_value("") == (None if is_dm else "")
        assert field.python_value("existing log") == "existing log"
    assert models.API4Conversation.user_id.null == is_dm
    assert models.API4Conversation.user_id.db_value("") == (None if is_dm else "")
    assert models.API4Conversation.user_id.db_value(None) == (None if is_dm else "")
    assert models.API4Conversation.user_id.db_value("real-user") == "real-user"
    assert models.Conversation.user_id.null
    assert models.Conversation.user_id.python_value(None) == ("" if is_dm else None)
    assert not models.UserCanvas.user_id.null


@requires_dm
@pytest.mark.parametrize("macos", [True, False])
def test_task_progress_and_document_sync_from_real_null(oracle_empty_db, monkeypatch, macos):
    from api.db.services import document_service
    from api.db.services.task_service import TaskService
    from common.constants import TaskStatus

    if macos:
        monkeypatch.setenv("MACOS", "1")
    else:
        monkeypatch.delenv("MACOS", raising=False)
    monkeypatch.setattr(document_service, "get_queue_length", lambda priority: 3)
    models.Document.create(id="doc", kb_id="kb", parser_id="naive", type="txt", created_by="u",
                           suffix="", run=TaskStatus.RUNNING.value, process_begin_at=datetime.now())
    models.Task.create(id="task", doc_id="doc", progress_msg="", begin_at=None)
    # Prove database stored NULL, and ORM returns the logical empty log.
    assert oracle_empty_db.execute_sql('SELECT "progress_msg" FROM "task"').fetchone()[0] is None
    assert models.Task.get_by_id("task").progress_msg == ""
    document_service.DocumentService._sync_progress([{"id": "doc", "process_begin_at": datetime.now()}])
    assert "3 tasks" in models.Document.get_by_id("doc").progress_msg
    TaskService.update_progress("task", {"progress": 0.2})  # documented optional message
    TaskService.update_progress("task", {"progress_msg": None, "progress": 0.4})
    TaskService.update_progress("task", {"progress_msg": "first log", "progress": 0.5})
    TaskService.update_progress("task", {"progress_msg": "second log", "progress": 0.1})
    task = models.Task.get_by_id("task")
    assert task.progress == 0.5
    assert task.progress_msg.strip().splitlines() == ["first log", "second log"]
    document_service.DocumentService._sync_progress([{"id": "doc", "process_begin_at": datetime.now()}])
    doc = models.Document.get_by_id("doc")
    assert doc.progress == 0.5
    assert doc.progress_msg.strip().splitlines() == ["first log", "second log"]


@requires_dm
def test_anonymous_session_save_list_query_and_stats(oracle_empty_db):
    from api.db.services.api_service import API4ConversationService
    from api.db.services.conversation_service import ConversationService

    models.Dialog.create(id="dialog", tenant_id="tenant", llm_id="", rerank_id="")
    API4ConversationService.save(id="anonymous1", dialog_id="dialog", user_id="", source="agent")
    API4ConversationService.save(id="anonymous2", dialog_id="dialog", user_id=None, source="agent")
    API4ConversationService.save(id="known", dialog_id="dialog", user_id="actual-user", source="agent")
    rows = oracle_empty_db.execute_sql('SELECT "user_id" FROM "api_4_conversation" ORDER BY "id"').fetchall()
    assert rows == [(None,), (None,), ("actual-user",)]
    assert {row.id for row in API4ConversationService.query(user_id="")} == {"anonymous1", "anonymous2"}
    assert {row.id for row in models.API4Conversation.select().where(models.API4Conversation.user_id != "actual-user")} == {
        "anonymous1", "anonymous2"
    }
    count, result = API4ConversationService.get_list("dialog", "tenant", 1, 10, "create_time", False)
    assert count == 3 and sorted(row["user_id"] for row in result) == ["", "", "actual-user"]
    stats = list(API4ConversationService.stats("tenant", "1900-01-01", "2999-12-31", "agent"))
    assert len(stats) == 1 and stats[0]["uv"] == 2 and stats[0]["pv"] == 3

    ConversationService.save(id="anonymous-chat", dialog_id="dialog", user_id="")
    assert models.Conversation.get_by_id("anonymous-chat").user_id == ""
    assert models.Conversation.get(models.Conversation.user_id == "").id == "anonymous-chat"


def test_connection_cleanup_never_closes_another_workers_long_connection(monkeypatch):
    db = models.DB
    foreign = Mock()
    before = time.time() - 300
    active = {id(foreign): PoolConnection(before, foreign, before)}
    monkeypatch.setattr(db, "_in_use", active)
    monkeypatch.setattr(db, "is_closed", lambda: True)
    models.close_connection()
    assert db._in_use == active
    foreign.close.assert_not_called()
    close = Mock()
    monkeypatch.setattr(db, "close", close)
    monkeypatch.setattr(db, "is_closed", lambda: False)
    monkeypatch.setattr(db, "in_transaction", lambda: True)
    models.close_connection()
    close.assert_not_called()
    monkeypatch.setattr(db, "in_transaction", lambda: False)
    models.close_connection()
    close.assert_called_once_with()
    foreign.close.assert_not_called()


def test_memory_name_validation_for_database_length(monkeypatch):
    from common.account_validation import valid_name
    from api.db.services.memory_service import MemoryService

    assert valid_name("a" * 128, 128)
    assert not valid_name(" " * 5, 128)
    assert valid_name("中" * 43, 128) is (not is_dm)
    if is_dm:
        # Check actual service validation body, without acquiring any DB connection.
        create = MemoryService.create_memory.__func__.__wrapped__
        assert create(MemoryService, "tenant", "中" * 43, ["raw"], "", "")[0] is False
        update = MemoryService.update_memory.__func__.__wrapped__
        with pytest.raises(ValueError, match="database column limit"):
            update(MemoryService, "tenant", "memory", {"name": "中" * 43})


def test_missing_digest_never_reuses_chunks():
    from api.db.services.task_service import reuse_prev_task_chunks

    task = {"digest": None, "from_page": 0}
    previous = [{"digest": None, "from_page": 0, "progress": 1.0, "chunk_ids": "old"}]
    assert reuse_prev_task_chunks(task, previous, {}) == 0
    assert previous[0]["chunk_ids"] == "old"
    assert "chunk_ids" not in task


@pytest.mark.parametrize("db_class, parent_class, error", [
    (models.RetryingPooledMySQLDatabase, models.PooledMySQLDatabase, models.OperationalError(2013, "Lost connection")),
    (models.RetryingPooledOceanBaseDatabase, models.PooledMySQLDatabase, models.OperationalError(2013, "Lost connection")),
    (models.RetryingPooledPostgresqlDatabase, models.PooledPostgresqlDatabase, models.OperationalError("connection closed")),
])
def test_transaction_sql_failure_is_not_replayed_on_other_backends(monkeypatch, db_class, parent_class, error):
    db = db_class("isolated", max_retries=2, retry_delay=0)
    execute = Mock(side_effect=error)
    reconnect = Mock()
    monkeypatch.setattr(parent_class, "execute_sql", execute)
    monkeypatch.setattr(db, "_handle_connection_loss", reconnect)
    monkeypatch.setattr(db, "in_transaction", lambda: True)
    with pytest.raises(models.OperationalError):
        db.execute_sql("UPDATE test SET counter=counter+1")
    assert execute.call_count == 1
    reconnect.assert_not_called()


@requires_dm
def test_agent_and_iframe_entry_generators_create_anonymous_session(oracle_empty_db, monkeypatch):
    from api.db.services import canvas_service, conversation_service

    models.Dialog.create(id="dialog", tenant_id="tenant", llm_id="", rerank_id="")
    models.UserCanvas.create(id="agent", user_id="tenant", dsl={})

    class FakeCanvas:
        error = None

        def __init__(self, *args, **kwargs):
            pass

        def reset(self):
            pass

        async def run(self, **kwargs):
            assert kwargs["user_id"] == ""
            yield {"event": "message", "data": {"content": "ok"}}

        def get_reference(self):
            return []

        def __str__(self):
            return "{}"

    monkeypatch.setattr(canvas_service, "Canvas", FakeCanvas)

    async def run():
        replies = [part async for part in canvas_service.completion("tenant", "agent", query="hello", user_id=None)]
        session_id = json.loads(replies[0][5:])["session_id"]
        assert models.API4Conversation.get_by_id(session_id).user_id == ""
        assert models.API4Conversation.get_by_id(session_id).message[-1]["content"] == "ok"
        replies = [part async for part in conversation_service.async_iframe_completion("dialog", "hello")]
        session_id = json.loads(replies[0][5:])["data"]["session_id"]
        assert models.API4Conversation.get_by_id(session_id).user_id == ""

    asyncio.run(run())


def test_insert_replace_and_bulk_query_do_not_mutate_input_dicts():
    row = {"id": "task", "doc_id": "doc", "create_time": 1712345678000}
    original = row.copy()
    insert_query = models.Task.insert(row)
    _, params = insert_query.sql()
    assert row == original
    assert original["create_time"] in params
    # replace calls the same BaseModel.insert (DM compilation is unsupported;
    # query construction itself must never contaminate the caller).
    models.Task.replace(row)
    assert row == original
    models.Task.insert_many([row]).sql()
    assert json.loads(json.dumps(row)) == original
    missing_timestamp = {"id": "task2", "doc_id": "doc"}
    models.Task.insert(missing_timestamp).sql()
    assert missing_timestamp == {"id": "task2", "doc_id": "doc"}


@requires_dm
def test_db_bulk_insert_and_update_do_not_inject_timestamps_into_caller(oracle_empty_db):
    from api.db.db_utils import bulk_insert_into_db
    from api.db.services.task_service import TaskService
    from api.db.services.dialog_service import DialogService
    from api.db.services.user_service import UserService

    row = {"id": "task", "doc_id": "doc", "priority": 0, "create_time": 1712345678000}
    original = row.copy()
    bulk_insert_into_db(models.Task, [row], replace_on_conflict=True)
    assert row == original
    assert models.Task.get_by_id("task").create_time == original["create_time"]
    row["priority"] = 1
    bulk_insert_into_db(models.Task, [row], replace_on_conflict=True)
    assert json.loads(json.dumps(row)) == {**original, "priority": 1}
    assert models.Task.get_by_id("task").priority == 1
    bulk_row = {"id": "second", "doc_id": "doc"}
    bulk_insert_into_db(models.Task, [bulk_row])
    assert bulk_row == {"id": "second", "doc_id": "doc"}

    service_row = {"id": "third", "doc_id": "doc", "priority": 0}
    TaskService.insert_many([service_row])
    assert json.loads(json.dumps(service_row)) == {"id": "third", "doc_id": "doc", "priority": 0}
    update = {"priority": 2}
    TaskService.update_by_id("third", update)
    assert json.loads(json.dumps(update)) == {"priority": 2}
    bulk_update = {"id": "third", "priority": 3}
    TaskService.update_many_by_id([bulk_update])
    assert json.loads(json.dumps(bulk_update)) == {"id": "third", "priority": 3}
    assert models.Task.get_by_id("third").priority == 3

    models.Dialog.create(id="dialog", tenant_id="tenant", llm_id="", rerank_id="")
    dialog = {"id": "dialog", "name": "updated"}
    DialogService.update_many_by_id([dialog])
    assert json.loads(json.dumps(dialog)) == {"id": "dialog", "name": "updated"}

    models.User.create(id="u", email="u@example.invalid", nickname="user")
    user = {"nickname": "updated"}
    UserService.update_user("u", user)
    assert json.loads(json.dumps(user)) == {"nickname": "updated"}


def test_redis_serialization_errors_do_not_retry_or_touch_network():
    from rag.utils.redis_conn import REDIS_CONN
    product = type(REDIS_CONN).queue_product
    fake = Mock()
    fake.__open__ = Mock()
    with pytest.raises(TypeError, match="keys must be"):
        product(fake, "test-queue", {models.Task.create_time: 123})
    fake.REDIS.xadd.assert_not_called()
    fake.__open__.assert_not_called()
    with pytest.raises(TypeError, match="not JSON serializable"):
        product(fake, "test-queue", {"data": object()})
    fake.REDIS.xadd.assert_not_called()
    fake.__open__.assert_not_called()
    assert product(fake, "test-queue", {"id": "task"})
    sent = fake.REDIS.xadd.call_args.args
    assert sent[0] == "test-queue" and json.loads(sent[1]["message"]) == {"id": "task"}
    fake.REDIS.xadd.reset_mock()
    fake.REDIS.xadd.side_effect = RuntimeError("test connection unavailable")
    assert product(fake, "test-queue", {"id": "task"}) is False
    assert fake.REDIS.xadd.call_count == 3
    assert fake.__open__.call_count == 3


@requires_dm
def test_regular_parse_and_debug_dataflow_write_and_enqueue_json(oracle_empty_db, monkeypatch):
    from api.db.services import task_service
    from rag.utils.redis_conn import REDIS_CONN

    class RecordingRedis:
        queue_product = type(REDIS_CONN).queue_product

        def __init__(self):
            self.REDIS = Mock()
            self.__open__ = Mock()

    fake = RecordingRedis()
    monkeypatch.setattr(task_service, "REDIS_CONN", fake)
    monkeypatch.setattr(task_service.settings, "get_svr_queue_name", lambda priority: "test-queue")
    monkeypatch.setattr(task_service.DocumentService, "get_chunking_config", lambda doc_id: {"parser_config": {}})
    monkeypatch.setattr(task_service.DocumentService, "get_knowledgebase_id", lambda doc_id: "kb")
    monkeypatch.setattr(task_service.DocumentService, "begin2parse", lambda *args, **kwargs: None)
    monkeypatch.setattr(task_service.DocumentService, "update_by_id", lambda *args, **kwargs: 1)

    task_service.queue_tasks({"id": "doc", "type": "txt", "parser_id": "naive"}, "bucket", "text", 0)
    payload = json.loads(fake.REDIS.xadd.call_args.args[1]["message"])
    assert payload["doc_id"] == "doc" and payload["priority"] == 0
    assert models.Task.get_by_id(payload["id"]).digest == payload["digest"]

    # A dataflow retry uses the same ID and executes the DM upsert path twice.
    for priority in (0, 1):
        result = task_service.queue_dataflow("tenant", "flow", "dataflow-task", file={"name": "data.txt"}, priority=priority)
        assert result == (True, "")
        payload = json.loads(fake.REDIS.xadd.call_args.args[1]["message"])
        assert payload["id"] == "dataflow-task" and payload["priority"] == priority
        assert payload["dataflow_id"] == "flow" and payload["file"] == {"name": "data.txt"}
        assert models.Task.get_by_id("dataflow-task").priority == priority
    assert fake.REDIS.xadd.call_count == 3
    fake.__open__.assert_not_called()
