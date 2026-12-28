"""No live DB/ODBC calls; exercise compatibility and generated MySQL SQL."""
import sys
from types import SimpleNamespace

import pytest
from playhouse.pool import PooledMySQLDatabase

from api.db import db_models as models
from common.sqlserver import sqlserver_odbc_driver


def test_sqlserver_driver_selection(monkeypatch):
    for available, expected in ((["ODBC Driver 17 for SQL Server"], "17"),
                                (["ODBC Driver 18 for SQL Server"], "18"),
                                (["ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server"], "17")):
        monkeypatch.setitem(sys.modules, "pyodbc", SimpleNamespace(drivers=lambda: available))
        assert sqlserver_odbc_driver() == f"ODBC Driver {expected} for SQL Server"
    monkeypatch.setitem(sys.modules, "pyodbc", SimpleNamespace(drivers=lambda: []))
    with pytest.raises(RuntimeError, match="not installed"):
        sqlserver_odbc_driver()


@pytest.mark.skipif(not isinstance(models.DB, PooledMySQLDatabase), reason="run with DB_TYPE=mysql")
def test_mysql_field_defaults_and_sql():
    assert not models.Tenant.llm_id.null
    assert models.Tenant.llm_id.db_value("") == ""
    assert models.TenantLLM.llm_name.db_value("") == ""
    sql, params = models.Tenant.select().where(models.Tenant.llm_id.in_(["", "chat"])).sql()
    assert "`t1`.`llm_id` IN (%s, %s)" in sql and params == ["", "chat"]
    sql, params = models.Document.select().where(models.Document.name.contains("abc")).sql()
    assert "LIKE" in sql and params == ["%abc%"]
    sql, _ = (models.Task.insert_many([{"id": "t", "doc_id": "d", "from_page": 0, "to_page": 1}])
              .on_conflict(preserve=[models.Task.doc_id]).sql())
    assert "ON DUPLICATE KEY UPDATE" in sql
