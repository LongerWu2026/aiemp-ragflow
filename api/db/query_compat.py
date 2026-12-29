"""Database-aware validation for dynamic ordering of ORM queries."""
from peewee import BooleanField, CharField, DateField, DateTimeField, DecimalField, FloatField, IntegerField, TimeField, UUIDField

from api.db.dameng_database import DamengDatabase


class InvalidSortField(ValueError):
    """The requested sort field is absent or cannot be ordered by this database."""


_DAMENG_SORTABLE_FIELDS = (
    BooleanField, CharField, DateField, DateTimeField, DecimalField,
    FloatField, IntegerField, TimeField, UUIDField,
)


def resolve_sort_field(model, name):
    """Resolve only actual model fields; Oracle-mode DM cannot order LOBs.

    MySQL and PostgreSQL retain ordering on their existing real fields.
    Also accept a model field instance from internal callers.
    """
    if isinstance(name, str):
        field = model._meta.fields.get(name)
    else:
        field = model._meta.fields.get(getattr(name, "name", None))
        if field is not name:
            field = None
    if field is None:
        raise InvalidSortField(f"Unknown sort field {name!r}.")
    if isinstance(model._meta.database, DamengDatabase) and not isinstance(field, _DAMENG_SORTABLE_FIELDS):
        raise InvalidSortField(f"Cannot sort by {field.name!r} on DaMeng; choose a scalar field.")
    return field
