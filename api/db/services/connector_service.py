#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
import logging
from datetime import datetime
from typing import Tuple, List

from anthropic import BaseModel
from peewee import MySQLDatabase, SQL, fn

from api.db import InputType
from api.db.db_models import DB, Connector, SyncLogs, Connector2Kb, Knowledgebase, DateTimeTzField
from api.db.dameng_database import DamengDatabase
from api.db.services.common_service import CommonService
from api.db.services.document_service import DocumentService
from api.db.services.document_service import DocMetadataService
from common.misc_utils import get_uuid
from common.constants import TaskStatus
from common import settings
from common.time_utils import current_timestamp, timestamp_to_date

class ConnectorService(CommonService):
    model = Connector

    @classmethod
    def resume(cls, connector_id, status):
        for c2k in Connector2KbService.query(connector_id=connector_id):
            task = SyncLogsService.get_latest_task(connector_id, c2k.kb_id)
            if not task:
                if status == TaskStatus.SCHEDULE:
                    SyncLogsService.schedule(connector_id, c2k.kb_id)
                    ConnectorService.update_by_id(connector_id, {"status": status})
                    return

            if task.status == TaskStatus.DONE:
                if status == TaskStatus.SCHEDULE:
                    SyncLogsService.schedule(connector_id, c2k.kb_id, task.poll_range_end, total_docs_indexed=task.total_docs_indexed)
                    ConnectorService.update_by_id(connector_id, {"status": status})
                    return

            task = task.to_dict()
            task["status"] = status
            SyncLogsService.update_by_id(task["id"], task)
        ConnectorService.update_by_id(connector_id, {"status": status})

    @classmethod
    def list(cls, tenant_id):
        fields = [
            cls.model.id,
            cls.model.name,
            cls.model.source,
            cls.model.status
        ]
        return list(cls.model.select(*fields).where(
            cls.model.tenant_id == tenant_id
        ).dicts())

    @classmethod
    def rebuild(cls, kb_id:str, connector_id: str, tenant_id:str):
        from api.db.services.file_service import FileService
        e, conn = cls.get_by_id(connector_id)
        if not e:
            return None
        SyncLogsService.filter_delete([SyncLogs.connector_id==connector_id, SyncLogs.kb_id==kb_id])
        docs = DocumentService.query(source_type=f"{conn.source}/{conn.id}", kb_id=kb_id)
        err = FileService.delete_docs([d.id for d in docs], tenant_id)
        SyncLogsService.schedule(connector_id, kb_id, reindex=True)
        return err


class SyncLogsService(CommonService):
    model = SyncLogs

    @classmethod
    def _append_log(cls, field, message):
        db = cls.model._meta.database
        if isinstance(db, DamengDatabase):
            # Oracle-mode DM treats NULL as the empty operand of ||.
            return field.concat(message)
        value = fn.COALESCE(field, "")
        if isinstance(db, MySQLDatabase):
            return fn.CONCAT(value, message)
        return value.concat(message)

    @classmethod
    def list_sync_tasks(cls, connector_id=None, page_number=None, items_per_page=15) -> Tuple[List[dict], int]:
        # Match both foreign keys. Duplicate legacy links must not multiply
        # task rows; prefer the latest setting for the exact connector/KB pair.
        link = (Connector2Kb.select(Connector2Kb.auto_parse)
                .where((Connector2Kb.connector_id == cls.model.connector_id) &
                       (Connector2Kb.kb_id == cls.model.kb_id)))
        auto_parse = link.order_by(Connector2Kb.update_time.desc(), Connector2Kb.id.desc()).limit(1).alias("auto_parse")
        fields = [
            cls.model.id, cls.model.connector_id, cls.model.kb_id,
            cls.model.update_date, cls.model.poll_range_start, cls.model.poll_range_end,
            cls.model.new_docs_indexed, cls.model.total_docs_indexed, cls.model.error_msg,
            cls.model.full_exception_trace, cls.model.error_count, Connector.name,
            Connector.source, Connector.tenant_id, Connector.timeout_secs,
            Knowledgebase.name.alias("kb_name"), Knowledgebase.avatar.alias("kb_avatar"),
            auto_parse, cls.model.from_beginning.alias("reindex"), cls.model.status,
            cls.model.update_time,
        ]
        if not connector_id:
            fields.append(Connector.config)

        # IDs and scalar joins only in the count/page query. No DISTINCT or
        # GROUP BY over TEXT/CLOB, and no fetching every task to count in Python.
        base = (cls.model.select(cls.model.id)
                .join(Connector, on=(cls.model.connector_id == Connector.id))
                .join(Knowledgebase, on=(cls.model.kb_id == Knowledgebase.id))
                .where(fn.EXISTS(link.select(SQL("1")))))
        if connector_id:
            base = base.where(cls.model.connector_id == connector_id)
        else:
            if "postgres" in settings.DATABASE_TYPE.lower():
                cutoff = fn.NOW() - SQL("make_interval(mins => t2.refresh_freq)")
            elif isinstance(DB, DamengDatabase):
                cutoff = fn.DATEADD(SQL("MINUTE"), 0 - Connector.refresh_freq, SQL("CURRENT_TIMESTAMP"))
            else:
                cutoff = fn.NOW() - SQL("INTERVAL `t2`.`refresh_freq` MINUTE")
            base = base.where(
                Connector.input_type == InputType.POLL, Connector.status == TaskStatus.SCHEDULE,
                cls.model.status == TaskStatus.SCHEDULE, cls.model.update_date < cutoff,
            )
        base = base.order_by(cls.model.update_time.desc(), cls.model.id.desc())
        total = base.count()
        if page_number:
            ids = [row.id for row in base.paginate(page_number, items_per_page)]
            # Avoid MySQL's LIMIT-in-IN-subquery restriction and DM's IN size
            # limits; only the requested page IDs are ever materialized.
            rows = {}
            for offset in range(0, len(ids), 500):
                detail = base.select(*fields).where(cls.model.id.in_(ids[offset:offset + 500]))
                rows.update((row["id"], row) for row in detail.dicts())
            return [rows[key] for key in ids if key in rows], total
        query = base.select(*fields)
        return list(query.dicts()), total

    @classmethod
    def start(cls, id, connector_id):
        cls.update_by_id(id, {"status": TaskStatus.RUNNING, "time_started": datetime.now().strftime('%Y-%m-%d %H:%M:%S') })
        ConnectorService.update_by_id(connector_id, {"status": TaskStatus.RUNNING})

    @classmethod
    def done(cls, id, connector_id):
        cls.update_by_id(id, {"status": TaskStatus.DONE})
        ConnectorService.update_by_id(connector_id, {"status": TaskStatus.DONE})

    @classmethod
    def schedule(cls, connector_id, kb_id, poll_range_start=None, reindex=False, total_docs_indexed=0):
        try:
            if cls.model.select().where(cls.model.kb_id == kb_id, cls.model.connector_id == connector_id).count() > 100:
                rm_ids = [m.id for m in cls.model.select(cls.model.id).where(cls.model.kb_id == kb_id, cls.model.connector_id == connector_id).order_by(cls.model.update_time.asc()).limit(70)]
                deleted = cls.model.delete().where(cls.model.id.in_(rm_ids)).execute()
                logging.info(f"[SyncLogService] Cleaned {deleted} old logs.")
        except Exception as e:
            logging.exception(e)

        try:
            e = cls.query(kb_id=kb_id, connector_id=connector_id, status=TaskStatus.SCHEDULE)
            if e:
                logging.warning(f"{kb_id}--{connector_id} has already had a scheduling sync task which is abnormal.")
                return None
            reindex = "1" if reindex else "0"
            ConnectorService.update_by_id(connector_id, {"status": TaskStatus.SCHEDULE})
            return cls.save(**{
                "id": get_uuid(),
                "kb_id": kb_id, "status": TaskStatus.SCHEDULE, "connector_id": connector_id,
                "poll_range_start": poll_range_start, "from_beginning": reindex,
                "total_docs_indexed": total_docs_indexed
            })
        except Exception as e:
            logging.exception(e)
            task = cls.get_latest_task(connector_id, kb_id)
            if task:
                cls.model.update(status=TaskStatus.SCHEDULE,
                                 poll_range_start=poll_range_start,
                                 error_msg=cls._append_log(cls.model.error_msg, str(e)),
                                 full_exception_trace=cls._append_log(cls.model.full_exception_trace, str(e))
                                 ) \
                .where(cls.model.id == task.id).execute()
                ConnectorService.update_by_id(connector_id, {"status": TaskStatus.SCHEDULE})

    @classmethod
    def increase_docs(cls, id, min_update, max_update, doc_num, err_msg="", error_count=0):
        min_update = DateTimeTzField.normalize(min_update)
        max_update = DateTimeTzField.normalize(max_update)
        model = cls.model
        # These columns are ISO strings, not database timestamp columns. Legacy
        # rows can have different UTC offsets; SQL LEAST/GREATEST would compare
        # strings (or implicitly cast according to the database/session).
        # Update the counters first to acquire the row's write lock, then read
        # and update its bounds in the same transaction. Concurrent increments
        # remain serialized, and invalid old cursors roll back the counters.
        with model._meta.database.atomic():
            now = current_timestamp()
            model.update(
                new_docs_indexed=model.new_docs_indexed + doc_num,
                total_docs_indexed=model.total_docs_indexed + doc_num,
                error_msg=cls._append_log(model.error_msg, err_msg),
                error_count=model.error_count + error_count,
                update_time=now,
                update_date=timestamp_to_date(now),
            ).where(model.id == id).execute()
            row = model.select(model.poll_range_start, model.poll_range_end).where(model.id == id).first()
            if row is None:
                return
            starts = [bound for bound in (row.poll_range_start, min_update) if bound is not None]
            ends = [bound for bound in (row.poll_range_end, max_update) if bound is not None]
            model.update(
                poll_range_start=min(starts) if starts else None,
                poll_range_end=max(ends) if ends else None,
            ).where(model.id == id).execute()

    @classmethod
    def duplicate_and_parse(cls, kb, docs, tenant_id, src, auto_parse=True):
        from api.db.services.file_service import FileService
        if not docs:
            return None

        class FileObj(BaseModel):
            id: str
            filename: str
            blob: bytes

            def read(self) -> bytes:
                return self.blob

        errs = []
        files = [FileObj(id=d["id"], filename=d["semantic_identifier"]+(f"{d['extension']}" if d["semantic_identifier"][::-1].find(d['extension'][::-1])<0 else ""), blob=d["blob"]) for d in docs]
        doc_ids = []
        err, doc_blob_pairs = FileService.upload_document(kb, files, tenant_id, src)
        errs.extend(err)

        # Create a mapping from filename to metadata for later use
        metadata_map = {}
        for d in docs:
            if d.get("metadata"):
                filename = d["semantic_identifier"]+(f"{d['extension']}" if d["semantic_identifier"][::-1].find(d['extension'][::-1])<0 else "")
                metadata_map[filename] = d["metadata"]

        kb_table_num_map = {}
        for doc, _ in doc_blob_pairs:
            doc_ids.append(doc["id"])
            
            # Set metadata if available for this document
            if doc["name"] in metadata_map:
                if not DocMetadataService.update_document_metadata(doc["id"], metadata_map[doc["name"]]):
                    errs.append(f"Metadata sync failed for document {doc['id']}")
            
            if not auto_parse or auto_parse == "0":
                continue
            DocumentService.run(tenant_id, doc, kb_table_num_map)

        return errs, doc_ids

    @classmethod
    def get_latest_task(cls, connector_id, kb_id):
        return cls.model.select().where(
            cls.model.connector_id==connector_id,
            cls.model.kb_id == kb_id
        ).order_by(cls.model.update_time.desc()).first()


class Connector2KbService(CommonService):
    model = Connector2Kb

    @classmethod
    def link_connectors(cls, kb_id:str, connectors: list[dict], tenant_id:str):
        arr = cls.query(kb_id=kb_id)
        old_conn_ids = [a.connector_id for a in arr]
        connector_ids = []
        for conn in connectors:
            conn_id = conn["id"]
            connector_ids.append(conn_id)
            if conn_id in old_conn_ids:
                cls.filter_update([cls.model.connector_id==conn_id, cls.model.kb_id==kb_id], {"auto_parse": conn.get("auto_parse", "1")})
                continue
            cls.save(**{
                "id": get_uuid(),
                "connector_id": conn_id,
                "kb_id": kb_id,
                "auto_parse": conn.get("auto_parse", "1")
            })
            SyncLogsService.schedule(conn_id, kb_id, reindex=True)

        errs = []
        for conn_id in old_conn_ids:
            if conn_id in connector_ids:
                continue
            cls.filter_delete([cls.model.kb_id==kb_id, cls.model.connector_id==conn_id])
            e, conn = ConnectorService.get_by_id(conn_id)
            if not e:
                continue
            #SyncLogsService.filter_delete([SyncLogs.connector_id==conn_id, SyncLogs.kb_id==kb_id])
            # Do not delete docs while unlinking.
            SyncLogsService.filter_update([SyncLogs.connector_id==conn_id, SyncLogs.kb_id==kb_id, SyncLogs.status.in_([TaskStatus.SCHEDULE, TaskStatus.RUNNING])], {"status": TaskStatus.CANCEL})
            #docs = DocumentService.query(source_type=f"{conn.source}/{conn.id}")
            #err = FileService.delete_docs([d.id for d in docs], tenant_id)
            #if err:
            #    errs.append(err)
        return "\n".join(errs)

    @classmethod
    def list_connectors(cls, kb_id):
        fields = [
            Connector.id,
            Connector.source,
            Connector.name,
            cls.model.auto_parse,
            Connector.status
        ]
        return list(cls.model.select(*fields)\
                    .join(Connector, on=(cls.model.connector_id==Connector.id))\
                    .where(
                        cls.model.kb_id==kb_id
                    ).dicts()
        )


