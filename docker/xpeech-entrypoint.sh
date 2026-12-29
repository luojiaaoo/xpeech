#!/bin/sh
set -e

# Compose runs this through /bin/sh so bind mounts need only read permission.
case "${PUBLIC_PROTOCOL:-http}" in
    http)
        export XPEECH_LISTEN_OPTIONS=""
        export XPEECH_TLS_CONFIG=""
        ;;
    https)
        export XPEECH_LISTEN_OPTIONS="ssl"
        export XPEECH_TLS_CONFIG="
    ssl_certificate /etc/nginx/tls/fullchain.pem;
    ssl_certificate_key /etc/nginx/tls/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;"
        ;;
    *)
        echo "PUBLIC_PROTOCOL must be http or https" >&2
        exit 1
        ;;
esac

exec /docker-entrypoint.sh "$@"
