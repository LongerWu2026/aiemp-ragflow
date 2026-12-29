"""Convergent, non-destructive migration of the RAGFlow metadata schema on DM8.

The historical MySQL migrations intentionally skip existing columns, change
nullability indiscriminately and swallow errors. For Oracle-mode DaMeng compare
against the *current* ORM instead. DDL auto-commits; each step is independently
retryable and a failed/incompatible migration prevents startup.
"""
import logging
import math
import re

from api.db.dameng_database import quote_identifier

logger = logging.getLogger(__name__)

# Known historical typo only. Do not guess other column/table renames.
_RENAMES = {"task": {"process_duation": "process_duration"},
            "document": {"process_duation": "process_duration"}}

_TYPES = {
    "INT": "INTEGER", "INT4": "INTEGER", "INT8": "BIGINT",
    "VARCHAR2": "VARCHAR", "CHARACTER VARYING": "VARCHAR",
    "CLOB": "TEXT", "LONGTEXT": "TEXT", "LONGVARCHAR": "TEXT",
    "FLOAT": "REAL", "FLOAT4": "REAL", "DOUBLE": "REAL", "DOUBLE PRECISION": "REAL",
    "BOOLEAN": "BIT",
    "NUMBER": "DECIMAL", "NUMERIC": "DECIMAL", "DEC": "DECIMAL",
}


def _kind(data_type):
    raw = data_type.upper().split("(", 1)[0].strip()
    return _TYPES.get(raw, raw)


def _compatible(column, ddl_type):
    want, actual = _kind(ddl_type), _kind(column.data_type)
    if want == actual:
        if want == "VARCHAR":
            length = re.search(r"\((\d+)\)", ddl_type)
            return not length or (column.length is not None and column.length >= int(length.group(1)))
        return True
    # A wider existing column is safe; do not narrow it merely to match ORM.
    if want == "INTEGER" and actual == "BIGINT":
        return True
    if actual == "DECIMAL" and want in {"INTEGER", "BIGINT"}:
        # NUMBER metadata must explicitly guarantee integral values and enough
        # decimal digits for the *entire* signed target integer range.
        required_precision = 10 if want == "INTEGER" else 19
        return (column.scale == 0 and column.precision is not None
                and column.precision >= required_precision)
    return False


def _can_convert(column, ddl_type):
    old, new = _kind(column.data_type), _kind(ddl_type)
    return ((old in {"VARCHAR", "CHAR"} and new in {"VARCHAR", "TEXT", "TIMESTAMP"})
            or (old in {"SMALLINT", "INTEGER"} and new in {"INTEGER", "BIGINT"})
            or (old == "DATE" and new == "TIMESTAMP"))


def _field_type(db, field):
    return field.ddl_datatype(db.get_sql_context()).sql


def _default(field):
    default = field.default() if callable(field.default) else field.default
    if default is None:
        return None
    value = field.db_value(default)
    return None if value == "" else value


def _default_literal(value):
    # DM commits DDL independently. Embed only trusted scalar ORM defaults
    # (not request data) because DDL bind parameters may not be supported.
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int) or isinstance(value, float) and math.isfinite(value):
        return str(value)
    raise ValueError("unsupported default for adding a nullable column; migrate manually")


def _scalar(db, sql, params=()):
    cursor = db.execute_sql(sql, params)
    try:
        return cursor.fetchone()[0]
    finally:
        cursor.close()


def _fill_and_require(db, table, column, field):
    value = _default(field)
    if value is not None:
        db.execute_sql(f"UPDATE {table} SET {column} = ? WHERE {column} IS NULL", (value,))
    if _scalar(db, f"SELECT COUNT(*) FROM {table} WHERE {column} IS NULL"):
        raise RuntimeError("existing NULL rows have no safe model default; backfill real values before retrying")
    db.execute_sql(f"ALTER TABLE {table} ALTER COLUMN {column} SET NOT NULL")


def migrate_model(db, model):
    name = model._meta.table_name
    table = quote_identifier(name)
    def read_columns():
        return {c.name: c for c in db.get_schema_columns(name)}
    columns = read_columns()
    if not columns:
        raise RuntimeError(f"DaMeng schema metadata missing for {name}")
    primary = [field.column_name for field in model._meta.get_primary_keys()]
    actual_primary = db.get_primary_keys(name)
    if set(primary) != set(actual_primary):
        raise RuntimeError(f"DaMeng primary key mismatch on {name}: expected {primary}, actual {actual_primary}; repair without dropping existing data")

    for old, new in _RENAMES.get(name, {}).items():
        if old in columns and new not in columns:
            db.execute_sql(f"ALTER TABLE {table} ALTER COLUMN {quote_identifier(old)} RENAME TO {quote_identifier(new)}")
            columns = read_columns()

    folded = {key.casefold(): key for key in columns}
    for field in model._meta.sorted_fields:
        key = field.column_name
        column = quote_identifier(key)
        try:
            ddl_type = _field_type(db, field)
            actual = columns.get(key)
            if actual is None:
                if key.casefold() in folded:
                    raise RuntimeError(f"case mismatch: found {folded[key.casefold()]!r}, expected {key!r}")
                if key in primary:
                    raise RuntimeError("missing primary-key column; cannot invent keys")
                default = _default(field)
                if not field.null and default is None and _scalar(db, f"SELECT COUNT(*) FROM {table}"):
                    raise RuntimeError("required new column has existing rows and no safe model default")
                # A single ADD ... DEFAULT statement lets DM fill old rows
                # atomically with the schema change. Never run blanket UPDATE
                # on a pre-existing nullable column: NULL may be intentional.
                default_clause = f" DEFAULT {_default_literal(default)}" if field.null and default is not None else ""
                db.execute_sql(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}{default_clause} NULL")
                actual = read_columns().get(key)
                if actual is None:
                    raise RuntimeError("added column is missing from metadata")
            if not _compatible(actual, ddl_type):
                if not _can_convert(actual, ddl_type):
                    raise RuntimeError(f"unsafe type conversion from {actual.data_type} "
                                       f"(precision={actual.precision}, scale={actual.scale}) to {ddl_type}; "
                                       "manual migration required")
                # Older RAGFlow migrations created an ordinary api_key index
                # on tenant_llm before the field became unindexed TEXT. DM cannot
                # retain that index on a CLOB. Remove only this known obsolete
                # non-unique, single-column index (never a key/custom index).
                if (name, key) == ("tenant_llm", "api_key") and _kind(ddl_type) == "TEXT":
                    for idx in db.get_indexes(name):
                        if (idx.name.casefold() == "tenant_llm_api_key" and not idx.unique
                                and [c.casefold() for c in idx.columns] == ["api_key"]):
                            db.execute_sql(f"DROP INDEX {quote_identifier(idx.name)}")
                db.execute_sql(f"ALTER TABLE {table} MODIFY {column} {ddl_type}")
                actual = read_columns()[key]
                if not _compatible(actual, ddl_type):
                    raise RuntimeError(f"type conversion did not produce {ddl_type}")
            if field.null and not actual.nullable:
                db.execute_sql(f"ALTER TABLE {table} ALTER COLUMN {column} SET NULL")
            elif not field.null and actual.nullable and key not in primary:
                _fill_and_require(db, table, column, field)
            actual = read_columns()[key] if actual.nullable != field.null and key not in primary else actual
            if key not in primary and actual.nullable != field.null:
                raise RuntimeError("nullability still differs after migration")
        except Exception as exc:
            raise RuntimeError(f"DaMeng schema migration failed at {name}.{key}: {exc}") from exc

    # DM secondary index keys have a page-dependent byte limit. These two
    # known historical non-unique credential indexes were generated by Peewee;
    # no Langfuse query uses the keys for lookup. Retain all custom indexes.
    existing_indexes = {idx.name.casefold(): idx for idx in db.get_indexes(name)}
    if name == "tenant_langfuse":
        requested = {idx._name.casefold() for idx in model._meta.fields_to_index()}
        for key in ("secret_key", "public_key"):
            index_name = f"tenantlangfuse_{key}"
            index = existing_indexes.get(index_name)
            if (index_name not in requested and index and not index.unique
                    and [col.casefold() for col in index.columns] == [key]):
                db.execute_sql(f"DROP INDEX {quote_identifier(index.name)}")
                del existing_indexes[index_name]

    # Preserve existing/custom indexes; only create missing ORM indexes.
    for index in model._meta.fields_to_index():
        expected_columns = tuple(field.column_name.casefold() for field in index._expressions)
        def matches(current):
            return tuple(col.casefold() for col in current.columns) == expected_columns and (not index._unique or current.unique)
        if index._name.casefold() in existing_indexes:
            if not matches(existing_indexes[index._name.casefold()]):
                raise RuntimeError(f"DaMeng index definition mismatch at {name}.{index._name}; inspect existing index")
            continue
        if any(matches(current) for current in existing_indexes.values()):
            continue
        try:
            sql, params = model._schema._create_index(index, safe=False).query()
            db.execute_sql(sql, params)
        except Exception as exc:
            raise RuntimeError(f"DaMeng schema migration failed at index {name}.{index._name}: {exc}") from exc


def migrate_schema(db, models):
    for model in models:
        migrate_model(db, model)
    logger.info("DaMeng metadata schema matches current RAGFlow models")
