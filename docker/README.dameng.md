# RAGFlow 0.24 / DM8 Oracle mode

The default `docker-compose.yml` still uses MySQL. Use `docker-compose-dameng.yml`
for external DaMeng instead; both CPU and GPU containers explicitly receive
`DB_TYPE=dameng` and no longer depend on MySQL. No database container is started
or installed for you. Keep your real connection settings in a private env file. The separate `RAGFLOW_DM_IMAGE` variable prevents accidentally using the upstream MySQL-only image from `.env`.

```sh
cd docker
# Create a separate private file, not a replacement for .env.
cp .env.dameng.example $HOME/ragflow-dameng.local.env
# Edit the private file (host, user, schema, password, image).
chmod 600 $HOME/ragflow-dameng.local.env
# Check the configuration without starting containers; don't print secrets.
docker compose --env-file .env --env-file $HOME/ragflow-dameng.local.env \
  -f docker-compose-dameng.yml config --quiet
# When ready, explicitly deploy using the same two env files:
docker compose --env-file .env --env-file $HOME/ragflow-dameng.local.env \
  -f docker-compose-dameng.yml up -d
```

Use an initialized DM8 Oracle-compatible instance and an application-owned schema
with rights to create tables/indexes and alter its own metadata tables. The schema
name must match the real schema in DaMeng; don't use SYSDBA for production.
Unquoted identifiers are normalized to uppercase. For an existing schema created
with quoted mixed/lowercase ASCII letters (for example `"MixedCase"`), include
the double quotes in the configured schema value itself; in a Compose env file,
this can be written as `DM_SCHEMA='"MixedCase"'`. Unsupported identifiers fail
rather than silently select a similarly named schema.
`DM_HOST` must be reachable from inside the container. `host.docker.internal` is
appropriate only for a database on the Docker host; use the actual hostname/IP
for a remote server. Keep the other RAGFlow services configured in `.env` (document
store, Redis, object storage, CPU/GPU). Never enable the `mysql-only` profile for
this external-DM setup. CPU/GPU selection remains the `DEVICE`/`COMPOSE_PROFILES`
setting in `.env`. A locally customized `service_conf.yaml.template` continues to
be mounted; it must contain the `dameng` section shown in the repository.

Back up and stop all old application instances before upgrading an existing DM8
schema. The migration checks exact quoted table/column names, verifies relevant
column types/nullability, creates missing ORM columns/indexes, and fills required
new values only from defined model defaults. The previous uppercase lock table is
reused and held on an independent connection. If a conversion is unsupported or a
required key/value cannot be derived, startup fails at the affected table/column;
repair the existing data or schema explicitly before retrying. No rows/tables are
silently dropped or keys invented. DDL in DM8 can commit independently, so a
backup and staging restoration are essential. This is not a MySQL-to-DM data
migration utility; transferring records across database engines requires its own
validated migration. Avoid running mixed application versions concurrently.

New nullable columns with nonempty model defaults use a single
`ALTER TABLE ... ADD COLUMN ... DEFAULT ...` operation, so interruption between
DDL and data backfill no longer leaves newly added rows uninitialized. Existing
nullable columns are never blanket-updated: if a previous application version
was interrupted after adding a column but before backfill, inspect the affected
rows and intentionally repair only those that are known to need a default.
Migration also checks the precision and scale of legacy NUMBER/DECIMAL columns;
ambiguous or insufficient integral capacity is reported instead of silently
narrowing data.

The application keeps existing byte-length VARCHAR DDL on DM8. For user-facing
names, use values within the UTF-8 byte limits of the relevant columns. MySQL's
character-count behavior remains unchanged where applicable. Enlarging or
converting existing indexed VARCHAR columns to character-length DDL requires
checking the actual server version, charset, page size, row length and index
limits. In particular, older DM8 metadata views may not reliably distinguish
BYTE and CHAR declarations. Do not blindly widen every text column.

DM8 no longer requests ordinary secondary indexes on the Langfuse credential
values; queries use tenant IDs. Migration removes only the known generated
nonunique single-column indexes (`tenantlangfuse_secret_key`,
`tenantlangfuse_public_key`) that the current model no longer requests. Unique,
composite and differently named custom indexes are retained. If those custom
indexes cause key-length failures, review their definitions on a staging
database before changing them. For DM installations with small page sizes also
check the maximum field and record lengths before using very long credentials.

For optional Agent Microsoft SQL Server access, x86 uses ODBC Driver 17 and ARM64
uses Driver 18. Driver 18 enables encryption and certificate validation by default;
configure a valid server certificate instead of weakening TLS merely to connect.
