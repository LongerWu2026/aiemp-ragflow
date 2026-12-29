"""Database query and import safety regressions; no external database needed."""
from unittest.mock import Mock

import pytest
from peewee import OperationalError, SqliteDatabase

from api.db import db_models as models
from api.db.dameng_database import DamengDatabase


pytestmark = [
    pytest.mark.filterwarnings("ignore:pkg_resources is deprecated:UserWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning:rag.llm.embedding_model"),
]


@pytest.fixture
def evaluation_db():
    db = SqliteDatabase(":memory:")
    model = models.EvaluationCase
    with db.bind_ctx([model]), db.connection_context():
        db.create_tables([model])
        yield model


@pytest.mark.parametrize("bad_case", [{}, {"question": ""}, {"question": None}, {"question": "   "}, {"question": 7}, "invalid"])
def test_evaluation_import_rejects_bad_question_before_writing(evaluation_db, bad_case):
    from api.db.services.evaluation_service import EvaluationService

    result = EvaluationService.import_test_cases("dataset", [{"question": "valid"}, bad_case])
    assert result == (0, 2)
    assert evaluation_db.select().count() == 0


def test_evaluation_multi_batch_import_rolls_back_all_on_database_failure(evaluation_db, monkeypatch):
    from api.db.services import evaluation_service as service

    ids = iter([f"case{i}" for i in range(300)] + ["case0"])
    monkeypatch.setattr(service, "get_uuid", lambda: next(ids))
    result = service.EvaluationService.import_test_cases("dataset", [{"question": "valid"}] * 301)
    assert result == (0, 301)
    assert evaluation_db.select().count() == 0


def test_evaluation_valid_import_succeeds(evaluation_db):
    from api.db.services.evaluation_service import EvaluationService

    assert EvaluationService.import_test_cases("dataset", [{"question": " one "}, {"question": "two"}]) == (2, 0)
    assert {row.question for row in evaluation_db.select()} == {" one ", "two"}


def test_get_by_id_does_not_hide_connection_failure(monkeypatch):
    from api.db.services.common_service import CommonService

    class Service(CommonService):
        model = models.User

    # Test the real service body without opening the configured DB connection.
    get_by_id = Service.get_by_id.__func__.__wrapped__
    monkeypatch.setattr(models.User, "get_or_none", Mock(return_value=None))
    assert get_by_id(Service, "missing") == (False, None)
    record = object()
    monkeypatch.setattr(models.User, "get_or_none", Mock(return_value=record))
    assert get_by_id(Service, "present") == (True, record)
    monkeypatch.setattr(models.User, "get_or_none", Mock(side_effect=OperationalError("database unavailable")))
    with pytest.raises(OperationalError, match="database unavailable"):
        get_by_id(Service, "present")


def test_sort_whitelist_preserves_scalar_and_legacy_mysql_ordering():
    from api.db.query_compat import InvalidSortField, resolve_sort_field

    model = models.API4Conversation
    assert resolve_sort_field(model, "create_time") is model.create_time
    assert resolve_sort_field(model, model.create_time) is model.create_time
    for invalid in ("__dict__", "message.desc", "missing"):
        with pytest.raises(InvalidSortField, match="sort"):
            resolve_sort_field(model, invalid)
    if isinstance(models.DB, DamengDatabase):
        for invalid in ("message", "dsl"):
            with pytest.raises(InvalidSortField, match="sort"):
                resolve_sort_field(model, invalid)
    else:
        assert resolve_sort_field(model, "message") is model.message


@pytest.mark.skipif(not isinstance(models.DB, DamengDatabase), reason="Dameng mode forbids ordering by LOB fields")
def test_session_api_rejects_lob_sort_before_sql(monkeypatch):
    from api.db.query_compat import InvalidSortField
    from api.db.services.api_service import API4ConversationService
    from api.db.services.conversation_service import ConversationService

    execute = Mock(side_effect=AssertionError("Unexpected SQL execution"))
    monkeypatch.setattr(models.DB, "execute_sql", execute)
    # Invoke actual service methods (the DB-opening decorator is bypassed).
    for service, args in (
        (API4ConversationService, ("dialog", "tenant", 1, 10, "message", True)),
        (ConversationService, ("dialog", 1, 10, "message", False, None, None)),
    ):
        with pytest.raises(InvalidSortField, match="message"):
            service.get_list.__func__.__wrapped__(service, *args)
    execute.assert_not_called()


def test_invalid_sort_maps_to_api_argument_error():
    from api.db.query_compat import InvalidSortField
    from api.utils.api_utils import server_error_response
    from common.constants import RetCode

    result = server_error_response(InvalidSortField("Cannot sort by 'message' on DaMeng; choose a scalar field."))
    assert result["code"] == RetCode.ARGUMENT_ERROR
    assert "message" in result["message"]


@pytest.mark.skipif(not isinstance(models.DB, DamengDatabase), reason="Dameng mode forbids ordering by LOB fields")
def test_other_dynamic_list_services_reject_lobs_without_query(monkeypatch):
    from api.db.query_compat import InvalidSortField
    from api.db.services.dialog_service import DialogService
    from api.db.services.knowledgebase_service import KnowledgebaseService
    from api.db.services.mcp_server_service import MCPServerService
    from api.db.services.pipeline_operation_log_service import PipelineOperationLogService
    from api.db.services.search_service import SearchService

    execute = Mock(side_effect=AssertionError("Unexpected SQL execution"))
    monkeypatch.setattr(models.DB, "execute_sql", execute)
    cases = (
        (DialogService, "get_list", ("tenant", 1, 20, "description", True, None, None)),
        (DialogService, "get_by_tenant_ids", (["tenant"], "user", 1, 20, "prompt_config", False, "")),
        (KnowledgebaseService, "get_list", (["tenant"], "user", 1, 20, "description", True, None, None)),
        (KnowledgebaseService, "get_by_tenant_ids", (["tenant"], "user", 1, 20, "parser_config", False, "")),
        (MCPServerService, "get_servers", ("tenant", None, 1, 20, "variables", True, "")),
        (PipelineOperationLogService, "get_file_logs_by_kb_id", ("kb", 1, 20, "progress_msg", False, "", None, None, None)),
        (PipelineOperationLogService, "get_dataset_logs_by_kb_id", ("kb", 1, 20, "dsl", True, None)),
        (SearchService, "get_by_tenant_ids", (["tenant"], "user", 1, 20, "search_config", False, "")),
    )
    for service, name, args in cases:
        with pytest.raises(InvalidSortField, match="sort"):
            getattr(service, name).__func__.__wrapped__(service, *args)
    execute.assert_not_called()


@pytest.mark.parametrize("bad_value", [None, "", "   ", 123])
def test_single_evaluation_create_and_dataset_name_reject_blank_without_sql(bad_value, monkeypatch):
    from api.db.services.evaluation_service import EvaluationService

    execute = Mock(side_effect=AssertionError("Unexpected SQL execution"))
    monkeypatch.setattr(models.DB, "execute_sql", execute)
    assert EvaluationService.add_test_case("dataset", bad_value) == (False, "Question cannot be empty")
    assert EvaluationService.create_dataset(bad_value, "", ["kb"], "tenant", "user") == (False, "Dataset name cannot be empty")
    assert not EvaluationService.update_dataset("dataset", name=bad_value)
    execute.assert_not_called()


@pytest.mark.skipif(not isinstance(models.DB, DamengDatabase), reason="DaMeng adapter transaction simulation")
def test_evaluation_import_rolls_back_using_actual_dameng_transaction_adapter(monkeypatch, tmp_path):
    import sqlite3
    from api.db.services import evaluation_service as service

    class LocalConnection(sqlite3.Connection):
        @property
        def autoCommit(self):
            return self.isolation_level is None

        @autoCommit.setter
        def autoCommit(self, enabled):
            self.isolation_level = None if enabled else "DEFERRED"

    db = models.DB
    monkeypatch.setattr(db, "_connect", lambda: sqlite3.connect(tmp_path / "eval.db", factory=LocalConnection, isolation_level=None))
    monkeypatch.setattr(db, "_close", lambda conn: conn.close())
    ids = iter([f"case{i}" for i in range(300)] + ["case0"])
    monkeypatch.setattr(service, "get_uuid", lambda: next(ids))
    with db.connection_context():
        models.EvaluationCase.create_table(safe=False)
        assert service.EvaluationService.import_test_cases("dataset", [{"question": "valid"}] * 301) == (0, 301)
        assert models.EvaluationCase.select().count() == 0
        assert db.connection().autoCommit is True
