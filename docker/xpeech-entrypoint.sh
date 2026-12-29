#!/bin/sh
set -e

# Compose runs this through /bin/sh so bind mounts need only read permission.
case "${PUBLIC_PROTOCOL:-http}" in
    http)
        export XPEECH_LISTEN_OPTIONS=""
        export XPEECH_TLS_CONFIG=""
        ;;
    https)
        tls_dir=/etc/nginx/tls
        : "${TLS_CERT_FILE:?Set TLS_CERT_FILE for HTTPS}"
        : "${TLS_KEY_FILE:?Set TLS_KEY_FILE for HTTPS}"
        # Only interpolate safe file names into the nginx configuration.
        for name in "$TLS_CERT_FILE" "$TLS_KEY_FILE"; do
            case "$name" in
                *[!a-zA-Z0-9_.-]*)
                    echo "TLS_CERT_FILE and TLS_KEY_FILE must be file names using only letters, digits, dots, underscores and hyphens" >&2
                    exit 1
                    ;;
            esac
            if [ ! -f "$tls_dir/$name" ]; then
                echo "TLS file not found: $tls_dir/$name" >&2
                exit 1
            fi
        done
        export XPEECH_LISTEN_OPTIONS="ssl"
        export XPEECH_TLS_CONFIG="
    ssl_certificate $tls_dir/$TLS_CERT_FILE;
    ssl_certificate_key $tls_dir/$TLS_KEY_FILE;
    ssl_protocols TLSv1.2 TLSv1.3;"
        ;;
    *)
        echo "PUBLIC_PROTOCOL must be http or https" >&2
        exit 1
        ;;
esac

exec /docker-entrypoint.sh "$@"
