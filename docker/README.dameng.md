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

For optional Agent Microsoft SQL Server access, x86 uses ODBC Driver 17 and ARM64
uses Driver 18. Driver 18 enables encryption and certificate validation by default;
configure a valid server certificate instead of weakening TLS merely to connect.
