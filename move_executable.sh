#!/bin/sh

set -e

DEFAULT_BINS="a his j oo re tt"
INSTALL_DIR="${INSTALL_DIR:-$(pwd)/bin}"

FORCE=""
if [ "$1" = "--force" ]; then
    FORCE="1"
    shift
fi

if [ "$#" -gt 0 ]; then
    BINS="$*"
else
    BINS="$DEFAULT_BINS"
fi

BIN_DIR="$(pwd)/target/release"

if [ ! -d "$INSTALL_DIR" ]; then
    mkdir -p "$INSTALL_DIR"
fi

if [ -n "$FORCE" ]; then
    NEED="$BINS"
else
    NEED="$(
            # installw ships from the release build (built by `make install` /
            # `make install-all` in one cargo invocation); no debug build is
            # produced anymore.
            INSTALLW_BIN="${INSTALLW_BIN:-$(pwd)/target/release/installw}"
        if [ -x "$INSTALLW_BIN" ]; then
            INSTALL_DIR="$INSTALL_DIR" "$INSTALLW_BIN" --mode install -- $BINS
        else
            INSTALL_DIR="$INSTALL_DIR" cargo run -q --bin installw -- --mode install -- $BINS
        fi
    )"
fi

for bin in $NEED; do
    src="$BIN_DIR/$bin"
    if [ ! -f "$src" ] || [ ! -x "$src" ]; then
        echo "skip $bin (not built)" >&2
        continue
    fi

    dst="$INSTALL_DIR/$bin"

    # Remove any existing file first (including symlinks)
    if [ -e "$dst" ] || [ -L "$dst" ]; then
        rm -f "$dst"
    fi

    cp "$src" "$dst"
    echo "copied $dst <- $src"
done
