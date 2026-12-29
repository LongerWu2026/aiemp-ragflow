# Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

from common import settings


ACCOUNT_NAME_LIMIT = 100
TENANT_SUFFIX = "‘s Kingdom"


def text_length(value: str) -> int:
    """DM's default VARCHAR length is in bytes, unlike MySQL's characters."""
    return len(value.encode("utf-8")) if settings.DATABASE_TYPE.lower() == "dameng" else len(value)


def valid_name(value, max_length: int) -> bool:
    return isinstance(value, str) and bool(value.strip()) and text_length(value) <= max_length


def truncate_name(value: str, max_length: int) -> str:
    if settings.DATABASE_TYPE.lower() == "dameng":
        # Ignore only an incomplete final UTF-8 code point, never split one.
        return value.encode("utf-8")[:max_length].decode("utf-8", errors="ignore")
    return value[:max_length]


def account_nickname(value, email) -> str:
    """Provider/admin defaults may omit a nickname; explicit form edits are validated separately."""
    if not isinstance(value, str) or not value.strip():
        value = email.partition("@")[0] if isinstance(email, str) else ""
    if not value.strip():
        value = "user"
    nickname = truncate_name(value, ACCOUNT_NAME_LIMIT)
    return nickname if nickname.strip() else "user"


def tenant_name(nickname: str) -> str:
    return truncate_name(nickname, ACCOUNT_NAME_LIMIT - text_length(TENANT_SUFFIX)) + TENANT_SUFFIX
