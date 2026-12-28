"""Opt-in integration: only a dedicated, explicitly named DM8 test schema.

Never uses the app's service_conf or the configured business database. Set
RAGFLOW_DM_TEST=1 plus DM_TEST_HOST/PORT/USER/PASSWORD/SCHEMA. The schema must
start with RAGFLOW_TEST; the test creates and drops only its random new table.
"""
import json
import os
import uuid
from datetime import datetime

import pytest
from peewee import CharField, DateTimeField, Model, TextField

from api.db.dameng_database import PooledDamengDatabase

pytestmark = pytest.mark.skipif(os.getenv("RAGFLOW_DM_TEST") != "1", reason="requires opt-in dedicated DM8 test schema")


def test_dameng_long_lob_oracle_sql_paging_and_transactions():
    schema = os.environ["DM_TEST_SCHEMA"]
    assert schema.upper().startswith("RAGFLOW_TEST"), "refusing any non-test schema"
    db = PooledDamengDatabase("RAGFLOW_TEST", host=os.environ["DM_TEST_HOST"], port=int(os.getenv("DM_TEST_PORT", "5236")),
                             user=os.environ["DM_TEST_USER"], password=os.environ["DM_TEST_PASSWORD"], schema=schema, max_connections=2)
    table = "rf_test_" + uuid.uuid4().hex[:16]

    class Probe(Model):
        id = CharField(max_length=32, primary_key=True)
        name = CharField(max_length=128)
        payload = TextField(null=True)
        event_time = DateTimeField()

        class Meta:
            database = db
            table_name = table

    payload = json.dumps({"中文": "reader" * 20000}, ensure_ascii=False)
    with db.connection_context():
        assert not db.table_exists(table)
        Probe.create_table(safe=False)
        try:
            with db.atomic():
                Probe.create(id="a", name="Ab_C", payload=payload, event_time=datetime(2026, 1, 1))
                with pytest.raises(RuntimeError):
                    with db.atomic():
                        Probe.create(id="rollback", name="bad", event_time=datetime(2026, 1, 1))
                        raise RuntimeError("rollback nested transaction")
                Probe.create(id="b", name="xyz", event_time=datetime(2026, 2, 1))
            assert Probe.get(Probe.name.contains("ab_")).payload == payload
            assert Probe.select(db.extract_date("year", Probe.event_time)).where(Probe.id == "a").scalar() == 2026
            assert [r.id for r in Probe.select().order_by(Probe.id).paginate(2, 1)] == ["b"]
            assert not Probe.select().where(Probe.id == "rollback").exists()
            with pytest.raises(RuntimeError):
                with db.atomic():
                    Probe.delete().where(Probe.id == "a").execute()
                    raise RuntimeError("rollback root transaction")
            assert Probe.get_by_id("a").payload == payload
        finally:
            Probe.drop_table(safe=False)
    db.close_all()
