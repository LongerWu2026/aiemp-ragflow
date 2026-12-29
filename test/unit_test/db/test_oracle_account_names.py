"""Account and name compatibility, using no configured database or network services."""
import asyncio
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from api.db import db_models as models
from api.db.dameng_database import DamengDatabase
from api.db.services.user_service import UserService
from common import settings
from common.account_validation import account_nickname, tenant_name, valid_name


pytestmark = [
    pytest.mark.filterwarnings("ignore:pkg_resources is deprecated:UserWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning:rag.llm.embedding_model"),
    pytest.mark.filterwarnings("ignore:Tensorflow not installed:ImportWarning"),
]


class LocalConnection(sqlite3.Connection):
    @property
    def autoCommit(self):
        return self.isolation_level is None

    @autoCommit.setter
    def autoCommit(self, value):
        self.isolation_level = None if value else "DEFERRED"


@pytest.fixture
def oracle_users(monkeypatch, tmp_path):
    db = models.DB
    if not isinstance(db, DamengDatabase):
        pytest.skip("Oracle empty-string and case-insensitive query regression runs in DM mode")
    db.close_all()
    monkeypatch.setattr(db, "_connect", lambda: sqlite3.connect(tmp_path / "accounts.db", factory=LocalConnection, isolation_level=None))
    monkeypatch.setattr(db, "_close", lambda conn: conn.close())
    original = db.execute_sql

    def execute_sql(sql, params=None, *args, **kwargs):
        # Simulate Oracle's scalar empty-string binding only, not all SQL dialect behavior.
        if params is not None:
            params = tuple(None if isinstance(v, str) and not v else v for v in params)
        return original(sql, params, *args, **kwargs)

    monkeypatch.setattr(db, "execute_sql", execute_sql)
    with db.connection_context():
        models.User.create_table(safe=False)
    yield
    db.close_all()


def test_provider_name_fallback_user_creation_and_email_lookup(oracle_users):
    assert UserService.save(email="CaseSensitive@Example.org", nickname="", password="PasswordX")
    user = UserService.query_user("casesensitive@example.org", "PasswordX")
    assert user.nickname == "CaseSensitive"
    assert UserService.query_user("CASESENSITIVE@EXAMPLE.ORG", "passwordx") is None
    assert UserService.query_user_by_email("CASESENSITIVE@example.org")[0].id == user.id
    assert UserService.query(email="casesensitive@example.org", status="1")[0].id == user.id
    assert UserService.query(email="casesensitive@example.org", id="wrong") == []
    assert UserService.query(email=None, status="1") == []
    assert UserService.query(email="") == []

    # A historical duplicate must never silently select an arbitrary user.
    models.User.create(id="duplicate", nickname="Other", email="CASESENSITIVE@example.org", status="0")
    for lookup in (
        lambda: UserService.query_user("casesensitive@example.org", "PasswordX"),
        lambda: UserService.query_user_by_email("casesensitive@example.org"),
        lambda: UserService.query(email="casesensitive@example.org", status="1"),
    ):
        with pytest.raises(ValueError, match="Multiple accounts match"):
            lookup()


@pytest.mark.parametrize("mode", ["dameng", "mysql"])
def test_account_lengths_and_explicit_names(mode, monkeypatch):
    monkeypatch.setattr(settings, "DATABASE_TYPE", mode)
    nickname = "汉" * 100
    safe_nickname = account_nickname(nickname, "a@example.org")
    generated_tenant = tenant_name(safe_nickname)
    assert generated_tenant.endswith("‘s Kingdom")
    assert valid_name(safe_nickname, 100)
    assert valid_name(generated_tenant, 100)
    assert len(safe_nickname) == (33 if mode == "dameng" else 100)
    if mode == "dameng":
        assert len(generated_tenant.encode("utf-8")) <= 100
    assert account_nickname(None, "user@example.org") == "user"
    assert account_nickname("  ", None) == "user"
    assert account_nickname(" " * 200 + "x", "someone@example.org") == "user"
    assert not valid_name("", 100) and not valid_name(None, 100) and not valid_name("  ", 100)


@pytest.fixture
def isolated_app(monkeypatch):
    # Register the production routes but do not initialize any network services.
    monkeypatch.setattr(settings, "SECRET_KEY", "offline-test-only")
    monkeypatch.setattr(settings, "init_settings", lambda: None)
    import api.apps as apps
    import api.apps.mcp_server as mcp_app
    from api.utils import api_utils

    mock_user = SimpleNamespace(id="offline-tenant")
    monkeypatch.setattr(apps, "current_user", mock_user)
    monkeypatch.setattr(apps, "close_connection", lambda: None)
    monkeypatch.setattr(mcp_app, "current_user", mock_user)
    monkeypatch.setattr(api_utils.APIToken, "query", Mock(return_value=[SimpleNamespace(tenant_id="offline-tenant")]))
    monkeypatch.setattr(UserService, "query", Mock(return_value=[]))
    monkeypatch.setattr(mcp_app.MCPServerService, "get_by_id", Mock(return_value=(True, SimpleNamespace(
        tenant_id="offline-tenant", server_type="sse", name="previous", url="http://example.invalid", variables={}, headers={}
    ))))
    return apps.app


@pytest.mark.filterwarnings("ignore:Exception ignored in.*deepdoc/parser/resume/entities/res/:pytest.PytestUnraisableExceptionWarning")
def test_actual_routes_reject_invalid_names_before_persistence(isolated_app):
    async def run():
        client = isolated_app.test_client()
        cases = [
            ("/v1/user/register", {"nickname": "  ", "email": "u@example.org", "password": "no-decrypt"}),
            ("/v1/user/setting", {"nickname": None}),
            ("/v1/user/set_tenant_info", {"tenant_id": "tenant", "asr_id": "", "embd_id": "", "img2txt_id": "", "llm_id": "", "name": "a" * 101}),
            ("/v1/file/create", {"name": ""}),
            ("/v1/file/rename", {"file_id": "f", "name": " "}),
            ("/api/v1/file/create", {"name": ""}),
            ("/api/v1/file/rename", {"file_id": "f", "name": " "}),
            ("/v1/connector/set", {"name": "", "source": "test"}),
            ("/v1/connector/set", {"name": "source", "source": None}),
            ("/v1/mcp_server/create", {"name": "", "server_type": "sse", "url": "http://example.invalid"}),
            ("/v1/mcp_server/update", {"mcp_id": "mcp", "name": ""}),
            ("/v1/mcp_server/update", {"mcp_id": "mcp", "server_type": ""}),
            ("/v1/search/create", {"name": "a" * 129}),
        ]
        for path, payload in cases:
            response = await client.post(path, json=payload, headers={"Authorization": "Bearer offline-test"})
            body = await response.get_json()
            assert body["code"] in (101, 102, 400), (path, body)
            assert any(word in body["message"].lower() for word in ("name", "nickname", "type", "source")), (path, body)

    asyncio.run(run())
