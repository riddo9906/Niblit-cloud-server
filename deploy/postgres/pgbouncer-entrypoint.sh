#!/bin/sh
# Render pgbouncer.ini from the required POSTGRES_PASSWORD.
# The committed ini is a template with no password in it, because a default
# credential that works is a credential whatever its binding.
set -eu
: "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD must be set (see .env.example)}"
sed "s|__POSTGRES_PASSWORD__|${POSTGRES_PASSWORD}|g" \
  /etc/pgbouncer/pgbouncer.ini.template > /etc/pgbouncer/pgbouncer.ini
exec /entrypoint.sh "$@"
