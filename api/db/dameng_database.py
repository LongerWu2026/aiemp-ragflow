import logging
import re
from dataclasses import dataclass
from contextlib import contextmanager

import peewee
from peewee import (
    ColumnMetadata,
    Context,
    Expression,
    NodeList,
    OP,
    Value,
    Database,
    ImproperlyConfigured,
    IndexMetadata,
    OperationalError,
    SQL,
    fn,
)
from playhouse.pool import PooledDatabase  # type: ignore  # playhouse has no type stubs

logger = logging.getLogger(__name__)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def quote_identifier(identifier):
    if not _IDENTIFIER_RE.fullmatch(identifier or ""):
        raise OperationalError(f"Invalid DaMeng identifier: {identifier!r}")
    return f'"{identifier}"'


def _quote_identifier(identifier):
    return quote_identifier(identifier.upper())


def _require_dmPython():
    try:
        import dmPython  # noqa: F401

        return dmPython
    except ImportError as e:
        raise ImproperlyConfigured(
            "dmPython is required to use PooledDamengDatabase. "
            "Install it with the dmpython package."
        ) from e


def dameng_error_code(exc):
    """dmPython errors typically carry [CODE:-NNNN], not an integer arg."""
    for value in getattr(exc, "args", ()):
        if isinstance(value, int):
            return value if value < 0 else -value
    match = re.search(r"(?:\[CODE:\s*|\bError\s+|\[)\-([0-9]{4,6})\b", str(exc), re.I)
    return -int(match.group(1)) if match else None


def is_connection_error(exc):
    code = dameng_error_code(exc)
    if code is not None:
        return code in {-6001, -70019, -70028}
    message = str(exc).lower()
    return any(token in message for token in (
        "connection closed", "connection is closed", "connection lost", "connection reset",
        "server closed", "broken pipe", "not connected", "communication error",
        "网络通讯失败", "网络通信异常", "连接已关闭", "连接断开",
    )) or bool(re.search(r"\b08[0-9a-z]{3}\b", message))


def is_duplicate_key_error(exc):
    code = dameng_error_code(exc)
    if code is not None:
        return code in {-6602, -6625}
    message = str(exc).lower()
    return any(token in message for token in (
        "duplicate entry", "duplicate key", "unique constraint", "unique index", "违反唯一", "唯一性约束",
    ))


@dataclass(frozen=True)
class DamengColumn:
    name: str
    data_type: str
    nullable: bool
    length: int | None
    precision: int | None = None
    scale: int | None = None


class DamengContext(Context):
    def sql(self, obj):
        # Peewee contains/startswith/endswith emits ILIKE. Oracle mode LIKE
        # is case-sensitive; fold both operands, retaining the ESCAPE clause.
        if isinstance(obj, Expression) and obj.op == OP.ILIKE:
            rhs = obj.rhs
            if isinstance(rhs, NodeList) and len(rhs.nodes) == 3 and isinstance(rhs.nodes[1], SQL) and rhs.nodes[1].sql == "ESCAPE":
                rhs = NodeList((fn.LOWER(rhs.nodes[0]), *rhs.nodes[1:]))
            else:
                rhs = fn.LOWER(rhs if isinstance(rhs, peewee.Node) else Value(rhs, converter=False))
            obj = Expression(fn.LOWER(obj.lhs), OP.LIKE, rhs, flat=obj.flat)
        return super().sql(obj)


class DamengDatabase(Database):
    """
    Peewee database backend for DaMeng using dmPython.

    Accepted constructor kwargs are pulled from the service_conf.yaml
    "dameng" section: host, port, user, password, schema,
    max_connections, stale_timeout, and max_allowed_packet.
    """

    param = "?"

    context_class = DamengContext
    operations = {"ILIKE": "LIKE"}
    # DM LIMIT requires a count even when Peewee is given only an offset.
    limit_max = 9223372036854775807

    field_types = {
        **peewee.FIELD,
        "AUTO": "INT IDENTITY(1, 1)",
        "BIGAUTO": "BIGINT IDENTITY(1, 1)",
        "BOOL": "BIT",
        "BLOB": "BLOB",
        "LONGBLOB": "BLOB",
        "TEXT": "TEXT",
        "LONGTEXT": "TEXT",
        "DATETIME": "TIMESTAMP",
        "TIMESTAMP": "TIMESTAMP",
        "UUID": "VARCHAR(40)",
    }

    def __init__(self, database, **kwargs):
        self._dm_host = kwargs.pop("host", "localhost")
        self._dm_port = int(kwargs.pop("port", 5236))
        self._dm_user = kwargs.pop("user", "SYSDBA")
        self._dm_password = kwargs.pop("password", "")
        self._dm_schema = kwargs.pop("schema", self._dm_user)

        kwargs.pop("max_allowed_packet", None)
        kwargs.pop("max_connections", None)
        kwargs.pop("max_retries", None)
        kwargs.pop("retry_delay", None)

        super().__init__(database, **kwargs)

    def _connect(self):
        dmPython = _require_dmPython()
        try:
            conn = dmPython.connect(
                user=self._dm_user,
                password=self._dm_password,
                server=self._dm_host,
                port=self._dm_port,
                autoCommit=True,
            )
            if self._dm_schema:
                try:
                    cursor = conn.cursor()
                    cursor.execute(f"SET SCHEMA {quote_identifier(self._owner())}")
                    cursor.close()
                except Exception as exc:
                    conn.close()
                    raise OperationalError(f"SET SCHEMA failed: {exc}") from exc
            return conn
        except Exception as exc:
            raise OperationalError(f"DaMeng connect failed: {exc}") from exc

    def _connect_lock(self):
        # Never take the schema lock on the application/transaction connection.
        return DamengDatabase._connect(self)

    def _close(self, conn):
        try:
            conn.close()
        except Exception:
            pass

    def _is_closed(self, conn):
        try:
            if getattr(conn, "connection_dead", False):
                return True
            cursor = conn.cursor()
            try:
                cursor.execute("SELECT 1 FROM DUAL")
            finally:
                cursor.close()
            return False
        except Exception:
            return True

    def last_insert_id(self, cursor, query_type=None):
        try:
            return cursor.lastrowid
        except Exception:
            return None

    def rows_affected(self, cursor):
        return cursor.rowcount

    def _owner(self, schema=None):
        # Unquoted schema names follow SQL's uppercase normalization. An
        # explicitly quoted configuration denotes the exact existing owner.
        owner = schema or self._dm_schema or self._dm_user
        if owner.startswith('"') and owner.endswith('"'):
            owner = owner[1:-1]
        else:
            owner = owner.upper()
        quote_identifier(owner)  # reject malformed/unsupported identifiers
        return owner

    def _table_candidates(self, table):
        names = [table]
        lower = table.lower()
        upper = table.upper()
        if lower not in names:
            names.append(lower)
        if upper not in names:
            names.append(upper)
        return names

    def get_tables(self, schema=None):
        cursor = self.execute_sql(
            "SELECT TABLE_NAME FROM ALL_TABLES WHERE OWNER = ? ORDER BY TABLE_NAME",
            (self._owner(schema),),
        )
        return [row[0] for row in cursor.fetchall()]

    def get_schema_columns(self, table, schema=None):
        cursor = self.execute_sql(
            "SELECT COLUMN_NAME, DATA_TYPE, NULLABLE, DATA_LENGTH, DATA_PRECISION, DATA_SCALE "
            "FROM ALL_TAB_COLUMNS WHERE OWNER = ? AND TABLE_NAME = ? ORDER BY COLUMN_ID",
            (self._owner(schema), table),
        )
        try:
            return [DamengColumn(name, data_type, nullable == "Y", length, precision, scale)
                    for name, data_type, nullable, length, precision, scale in cursor.fetchall()]
        finally:
            cursor.close()

    def get_columns(self, table, schema=None):
        table_names = [table]
        cursor = self.execute_sql(
            "SELECT COLUMN_NAME, DATA_TYPE, NULLABLE, DATA_DEFAULT "
            "FROM ALL_TAB_COLUMNS "
            "WHERE OWNER = ? AND TABLE_NAME IN ({}) "
            "ORDER BY COLUMN_ID".format(", ".join(["?"] * len(table_names))),
            (self._owner(schema), *table_names),
        )
        primary_keys = set(self.get_primary_keys(table, schema=schema))
        return [
            ColumnMetadata(
                row[0].lower(),
                row[1],
                row[2] == "Y",
                row[0].lower() in primary_keys,
                table,
                row[3],
            )
            for row in cursor.fetchall()
        ]

    def get_indexes(self, table, schema=None):
        table_names = [table]
        cursor = self.execute_sql(
            "SELECT I.INDEX_NAME, I.UNIQUENESS, C.COLUMN_NAME "
            "FROM ALL_INDEXES I "
            "JOIN ALL_IND_COLUMNS C "
            "  ON I.OWNER = C.INDEX_OWNER "
            " AND I.INDEX_NAME = C.INDEX_NAME "
            " AND I.TABLE_NAME = C.TABLE_NAME "
            "WHERE I.OWNER = ? AND I.TABLE_NAME IN ({}) "
            "ORDER BY I.INDEX_NAME, C.COLUMN_POSITION".format(", ".join(["?"] * len(table_names))),
            (self._owner(schema), *table_names),
        )
        indexes = {}
        unique = {}
        for index_name, uniqueness, column_name in cursor.fetchall():
            name = index_name
            indexes.setdefault(name, []).append(column_name)
            unique[name] = uniqueness == "UNIQUE"
        return [
            IndexMetadata(name, None, columns, unique[name], table)
            for name, columns in indexes.items()
        ]

    def get_foreign_keys(self, table, schema=None):
        return []

    def table_exists(self, table, schema=None):
        # Match the exact name: a same-named table stored with different case
        # is NOT usable by the lowercase quoted identifiers peewee emits.
        cursor = self.execute_sql(
            "SELECT COUNT(*) FROM ALL_TABLES WHERE OWNER = ? AND TABLE_NAME = ?",
            (self._owner(schema), table),
        )
        return cursor.fetchone()[0] > 0

    def get_primary_keys(self, table, schema=None):
        table_names = [table]
        cursor = self.execute_sql(
            "SELECT COLS.COLUMN_NAME "
            "FROM ALL_CONSTRAINTS CONS, ALL_CONS_COLUMNS COLS "
            "WHERE CONS.CONSTRAINT_TYPE = 'P' "
            "  AND CONS.CONSTRAINT_NAME = COLS.CONSTRAINT_NAME "
            "  AND CONS.OWNER = COLS.OWNER "
            "  AND CONS.OWNER = ? "
            "  AND COLS.TABLE_NAME IN ({}) ORDER BY COLS.POSITION".format(", ".join(["?"] * len(table_names))),
            (self._owner(schema), *table_names),
        )
        return [row[0] for row in cursor.fetchall()]

    def conflict_statement(self, on_conflict, query):
        # Never silently execute a plain insert when conflict handling was requested.
        raise ValueError("DaMeng only supports explicit duplicate handling in application code.")

    def conflict_update(self, oc, query):
        if oc._preserve or oc._update or oc._where or oc._conflict_target or oc._conflict_constraint:
            raise ValueError(
                "DaMeng upsert is handled by api.db.db_utils.bulk_insert_into_db; "
                "Peewee on_conflict() is not supported by this backend."
            )
        return None

    @contextmanager
    def connection_context(self):
        opened = self.is_closed()
        if opened:
            self.connect()
        try:
            yield
        finally:
            if opened:
                self.close()

    def begin(self):
        self.connection().autoCommit = False

    def commit(self):
        conn = self.connection()
        conn.commit()
        conn.autoCommit = True

    def rollback(self):
        conn = self.connection()
        conn.rollback()
        conn.autoCommit = True

    def get_binary_type(self):
        return bytes

    def extract_date(self, date_part, date_field):
        part = date_part.upper()
        if part not in {"YEAR", "MONTH", "DAY", "HOUR", "MINUTE", "SECOND"}:
            raise ValueError(f"Unsupported date part: {date_part}")
        return fn.EXTRACT(NodeList((SQL(part + " FROM"), date_field)))

    def truncate_date(self, date_part, date_field):
        # TRUNC(date, 'DAY') truncates to the start of the week on DaMeng;
        # 'DD' is the start of the day.
        parts = {"year": "YYYY", "month": "MONTH", "day": "DD", "hour": "HH", "minute": "MI", "week": "IW"}
        part = parts.get(date_part.lower())
        if part is None:
            raise ValueError(f"Unsupported date part: {date_part}")
        return fn.TRUNC(date_field, SQL("'%s'" % part))


class PooledDamengDatabase(PooledDatabase, DamengDatabase):
    def _is_closed(self, conn):
        closed = DamengDatabase._is_closed(self, conn)
        if closed:
            DamengDatabase._close(self, conn)
        return closed

    def _can_reuse(self, conn):
        try:
            if not conn.autoCommit:
                conn.rollback()
                conn.autoCommit = True
            if self._is_closed(conn):
                return False
            return True
        except Exception:
            DamengDatabase._close(self, conn)
            return False


@contextmanager
def account_transaction(db):
    if not isinstance(db, DamengDatabase):
        yield
        return
    with db.connection_context(), db.atomic():
        yield
