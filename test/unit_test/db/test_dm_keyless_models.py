"""Keyless model regression: simulate Oracle empty-string binds without a real DB."""
import sqlite3
from unittest.mock import Mock

import pytest

from api.db import db_models as models
from api.db.dameng_database import DamengDatabase
from common.constants import LLMType

pytestmark = [
    pytest.mark.filterwarnings("ignore:pkg_resources is deprecated:UserWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning:rag.llm.embedding_model"),
]


class LocalConnection(sqlite3.Connection):
    @property
    def autoCommit(self):
        return self.isolation_level is None

    @autoCommit.setter
    def autoCommit(self, enabled):
        self.isolation_level = None if enabled else "DEFERRED"


@pytest.fixture
def oracle_db(monkeypatch):
    from api.db.services import tenant_llm_service as service

    if not isinstance(models.DB, DamengDatabase):
        pytest.skip("run with DB_TYPE=dameng")
    db = models.DB
    original = db.execute_sql

    def execute_sql(sql, params=None, *args, **kwargs):
        if params is not None:
            params = tuple(None if isinstance(v, str) and v == "" else v for v in params)
        return original(sql, params, *args, **kwargs)

    monkeypatch.setattr(db, "_connect", lambda: sqlite3.connect(":memory:", factory=LocalConnection, isolation_level=None))
    monkeypatch.setattr(db, "_close", lambda conn: conn.close())
    monkeypatch.setattr(db, "execute_sql", execute_sql)
    with db.connection_context():
        for model in (models.LLMFactories, models.LLM, models.TenantLLM):
            model.create_table(safe=False)
        factories = ("Ollama", "OpenAI", "Xinference", "Builtin")
        for factory in factories:
            models.LLMFactories.create(name=factory, tags="embedding")
        monkeypatch.setattr(service.settings, "FACTORY_LLM_INFOS", [{"name": f} for f in factories])
        for name in ("CHAT_CFG", "EMBEDDING_CFG", "ASR_CFG", "IMAGE2TEXT_CFG", "RERANK_CFG"):
            monkeypatch.setattr(service.settings, name, {})
        monkeypatch.delenv("COMPOSE_PROFILES", raising=False)
        monkeypatch.delenv("TEI_MODEL", raising=False)
        yield db


def test_oracle_keyless_legacy_and_explicit_model_selection(oracle_db, monkeypatch):
    from api.db.services import tenant_llm_service as service

    llm = models.TenantLLM
    svc = service.TenantLLMService
    base = "http://example.invalid"
    for factory, name, key, url in (
        ("Ollama", "legacy-empty", "", base),
        ("Ollama", "new-empty", svc.storage_api_key("Ollama", "", base), base),
        ("Ollama", "real-token", "actual-secret", base),
        ("Ollama", "no-endpoint", None, ""),
        ("Ollama", "space-endpoint", None, "   "),
        ("OpenAI", "cloud-unconfigured", "", base),
        ("Xinference", "seeded-catalog", "", base),
    ):
        llm.create(tenant_id="tenant", llm_factory=factory, llm_name=name, model_type="embedding", api_key=key, api_base=url)
    models.LLM.create(fid="Xinference", llm_name="seeded-catalog", model_type="embedding", tags="embedding", max_tokens=8192)
    llm.create(tenant_id="other", llm_factory="Ollama", llm_name="other-tenant", model_type="embedding", api_key="", api_base=base)

    assert llm.get(llm.llm_name == "legacy-empty").api_key is None
    assert llm.get(llm.llm_name == "new-empty").api_key == svc.EXPLICIT_KEYLESS
    assert {row["llm_name"] for row in svc.get_my_llms("tenant")} == {"legacy-empty", "new-empty", "real-token"}
    assert svc.get_api_key("tenant", "cloud-unconfigured@OpenAI") is None
    assert svc.get_api_key("tenant", "seeded-catalog@Xinference") is None
    assert svc.get_api_key("tenant", "other-tenant@Ollama") is None
    monkeypatch.setattr(service.TenantService, "get_by_id", lambda _: (True, Mock()))
    monkeypatch.setitem(service.EmbeddingModel, "Ollama", Mock(return_value="model-instance"))
    for model in ("legacy-empty", "new-empty", "real-token"):
        expected = "actual-secret" if model == "real-token" else ""
        assert svc.model_instance("tenant", LLMType.EMBEDDING.value, model + "@Ollama") == "model-instance"
        service.EmbeddingModel["Ollama"].assert_called_with(expected, model, base_url=base)


def test_explicit_system_default_and_builtin_keep_working(oracle_db, monkeypatch):
    from api.db.services import tenant_llm_service as service

    svc = service.TenantLLMService
    base = "http://example.invalid"
    configs = [
        ("Xinference", "selected", base), ("Xinference", "other-seed", base),
        ("Builtin", "flag-embedding", ""), ("Builtin", "tei-model", ""), ("Builtin", "other-builtin", ""),
    ]
    for factory, name, url in configs:
        models.LLM.create(fid=factory, llm_name=name, model_type="embedding", tags="embedding", max_tokens=8192)
        models.TenantLLM.create(tenant_id="tenant", llm_factory=factory, llm_name=name, model_type="embedding", api_key="", api_base=url)
    monkeypatch.setattr(service.settings, "EMBEDDING_CFG", {"model": "selected@Xinference", "factory": "Xinference", "api_key": "", "base_url": base})
    monkeypatch.setenv("COMPOSE_PROFILES", "tei-cpu")
    monkeypatch.setenv("TEI_MODEL", "tei-model")
    assert {row["llm_name"] for row in svc.get_my_llms("tenant")} == {"selected", "flag-embedding", "tei-model"}
    assert svc.query_configured("tenant", "selected@Xinference", "embedding")
    assert not svc.query_configured("tenant", "other-seed@Xinference", "embedding")
    assert svc.get_api_key("tenant", "flag-embedding@Builtin")
    assert svc.get_api_key("tenant", "tei-model@Builtin")
    assert svc.get_api_key("tenant", "other-builtin@Builtin") is None
    monkeypatch.setattr(service.TenantService, "get_by_id", lambda _: (True, Mock()))
    monkeypatch.setitem(service.EmbeddingModel, "Builtin", Mock(return_value="builtin-instance"))
    assert svc.model_instance("tenant", LLMType.EMBEDDING.value, "flag-embedding@Builtin") == "builtin-instance"


def test_storage_key_preserves_mysql_and_cloud_keys(monkeypatch):
    from api.db.services import tenant_llm_service as service

    svc = service.TenantLLMService
    base = "http://example.invalid"
    assert svc.storage_api_key("OpenAI", "", base) == ""
    assert svc.storage_api_key("Ollama", "real-token", base) == "real-token"
    assert svc.storage_api_key("Ollama", "", "") == ""
    monkeypatch.setattr(service, "DB", Mock())  # MySQL/non-DM branch
    assert svc.storage_api_key("Ollama", "", base) == ""
    assert svc.model_api_key("Ollama", None) is None
    assert svc.model_api_key("Ollama", "") == ""
    assert svc.model_api_key("Ollama", svc.EXPLICIT_KEYLESS) == svc.EXPLICIT_KEYLESS
    sql, _ = models.TenantLLM.select().where(svc.configured_condition()).sql()
    assert "IS NOT NULL" in sql and "EXISTS" not in sql


def test_oracle_add_model_route_stores_only_after_validation(oracle_db, monkeypatch):
    import asyncio
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType, SimpleNamespace
    from quart import Blueprint, Quart
    from api.db.services import tenant_llm_service as service

    # Load the actual API handler without importing api.apps' application-wide
    # startup (which would try to connect to Elasticsearch and other services).
    # The production request validation and ORM paths remain in use.
    auth = ModuleType("api.apps")
    auth.login_required = lambda handler: handler
    auth.current_user = SimpleNamespace(id="tenant")
    monkeypatch.setitem(sys.modules, "api.apps", auth)
    path = Path(__file__).resolve().parents[3] / "api" / "apps" / "llm_app.py"
    spec = importlib.util.spec_from_file_location("_keyless_llm_route", path)
    page = importlib.util.module_from_spec(spec)
    page.manager = Blueprint("llm_route_test", __name__)
    spec.loader.exec_module(page)
    monkeypatch.setattr(page, "get_allowed_llm_factories", lambda: [SimpleNamespace(name="Ollama")])
    instance = Mock()
    instance.encode.return_value = ([[1.0]], 1)
    constructor = Mock(return_value=instance)
    monkeypatch.setitem(page.EmbeddingModel, "Ollama", constructor)
    app = Quart(__name__)
    app.register_blueprint(page.manager)
    request_data = dict(llm_factory="Ollama", model_type="embedding", llm_name="my-local-model",
                        api_base="http://example.invalid", api_key="", max_tokens=8192)

    async def post(data):
        async with app.test_request_context("/add_llm", method="POST", json=data):
            response = await page.add_llm()
            return await response.get_json()

    verify = asyncio.run(post(dict(request_data, verify=True)))
    assert verify["data"]["success"]
    assert not models.TenantLLM.select().exists()
    instance.encode.side_effect = RuntimeError("unavailable")
    failed = asyncio.run(post(request_data))
    assert failed["code"] != 0
    assert not models.TenantLLM.select().exists()
    instance.encode.side_effect = None
    assert asyncio.run(post(request_data))["data"] is True
    assert models.TenantLLM.get().api_key == service.TenantLLMService.EXPLICIT_KEYLESS
    assert service.TenantLLMService.get_my_llms("tenant")[0]["llm_name"] == "my-local-model"
    constructor.assert_called_with(key="", model_name="my-local-model", base_url="http://example.invalid")
    # Editing a configured keyless row must preserve the distinction too.
    assert asyncio.run(post(request_data))["data"] is True
    assert models.TenantLLM.select().count() == 1
    assert models.TenantLLM.get().api_key == service.TenantLLMService.EXPLICIT_KEYLESS

    # The /list selector must agree with /my_llms about configured credentials.
    models.TenantLLM.create(tenant_id="tenant", llm_factory="OpenAI", llm_name="unconfigured", model_type="embedding", api_key="", api_base="http://example.invalid")
    monkeypatch.setattr(page.TenantLLMService, "ensure_mineru_from_env", lambda _: None)

    async def list_models():
        async with app.test_request_context("/list", method="GET"):
            response = await page.list_app()
            return await response.get_json()

    result = asyncio.run(list_models())["data"]
    assert result["Ollama"][0]["available"] is True
    assert result["OpenAI"][0]["available"] is False
