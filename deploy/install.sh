#!/bin/sh
set -eu

RELEASE_BASE_URL="${STEW_ENGINE_RELEASE_BASE_URL:-https://github.com/conn-castle/castle-steward-engine/releases/latest/download}"
RELEASE_BASE_URL="${RELEASE_BASE_URL%/}"
TMP_DIR=""

cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}

verify_checksums() {
    if command -v sha256sum >/dev/null 2>&1; then
        (cd "$1" && sha256sum -c checksums.txt >/dev/null)
    elif command -v shasum >/dev/null 2>&1; then
        (cd "$1" && shasum -a 256 -c checksums.txt >/dev/null)
    else
        echo "Error: neither sha256sum nor shasum is installed." >&2
        exit 1
    fi
}

main() {
    PATH="$HOME/.local/bin:$PATH"
    export PATH

    if ! command -v uv >/dev/null 2>&1; then
        curl -fsSL https://astral.sh/uv/install.sh | sh
    fi
    if ! command -v uv >/dev/null 2>&1 || ! command -v uvx >/dev/null 2>&1; then
        echo "Error: uv/uvx not found on PATH after installation." >&2
        exit 1
    fi

    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    TMP_DIR="$(mktemp -d)"

    curl -fsSL "$RELEASE_BASE_URL/checksums.txt" -o "$TMP_DIR/checksums.txt"
    expected_sha=""
    wheel_name=""
    extra=""
    read -r expected_sha wheel_name extra < "$TMP_DIR/checksums.txt" || :
    case "$wheel_name" in
        "" | */* | *..*)
            echo "Error: invalid checksums.txt format." >&2
            exit 1
            ;;
    esac
    if [ -z "$expected_sha" ] || [ -n "$extra" ]; then
        echo "Error: invalid checksums.txt format." >&2
        exit 1
    fi

    whl="$TMP_DIR/$wheel_name"
    curl -fsSL "$RELEASE_BASE_URL/$wheel_name" -o "$whl"
    verify_checksums "$TMP_DIR"

    uvx --from "$whl" stew-engine update --wheel "$whl"
    uvx --from "$whl" stew-engine install-launcher
    "$HOME/.local/bin/stew-engine" version

    printf '\nEnsure %s is on PATH. To configure the systemd/launchd service, see:\n' "$HOME/.local/bin"
    printf '  https://github.com/conn-castle/castle-steward-engine#installation\n'
}

main "$@"
