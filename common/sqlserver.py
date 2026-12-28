"""Resolve the installed Microsoft SQL Server ODBC driver, not host arch."""


def sqlserver_odbc_driver():
    import pyodbc

    installed = set(pyodbc.drivers())
    # 17 preserves historical TLS defaults on amd64. ARM installs 18, whose
    # default encrypted connection and certificate verification remain enabled.
    for name in ("ODBC Driver 17 for SQL Server", "ODBC Driver 18 for SQL Server"):
        if name in installed:
            return name
    raise RuntimeError("Microsoft ODBC Driver 17 or 18 for SQL Server is not installed")
