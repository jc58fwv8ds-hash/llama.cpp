#!/bin/bash
# install.sh - build llama-server in BUILD (default build-m5) and install it with serve.sh into DEST (default ~/rem5-serve):
# DEST/serve.sh, DEST/bin/{llama-server, its dylibs}, DEST/VERSION. The binaries look for their libraries next to themselves
# (@executable_path / @loader_path), so the source tree can be rebuilt or changed without touching what is installed.
# A running server keeps the old files open; restart it to use the new ones.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD=${BUILD:-$ROOT/build-m5}
DEST=${DEST:-$HOME/rem5-serve}

cmake --build "$BUILD" --config Release --target llama-server -j 8 >/dev/null

STAGE=$(mktemp -d "${DEST%/}.new.XXXXXX")
mkdir -p "$STAGE/bin"
cp "$BUILD/bin/llama-server" "$STAGE/bin/"
# the libraries llama-server loads, directly or through each other, by their install names (symlinks resolved to the files)
rdeps() { otool -L "$1" | tail -n +2 | sed -n -E 's#^[[:space:]]*@rpath/([^ ]+) .*#\1#p'; }
libs=""; todo=$(rdeps "$BUILD/bin/llama-server")
while [ -n "$todo" ]; do
    next=""
    for lib in $todo; do
        case " $libs " in *" $lib "*) continue ;; esac
        libs="$libs $lib"
        next="$next $(rdeps "$BUILD/bin/$lib")"
    done
    todo=$(echo $next)
done
for lib in $libs; do
    [ -e "$BUILD/bin/$lib" ] || { echo "install: $lib not found in $BUILD/bin" >&2; exit 1; }
    cp -L "$BUILD/bin/$lib" "$STAGE/bin/$lib"
done
fix_rpath() {   # $1 file, $2 new rpath
    local old
    for old in $(otool -l "$1" | grep -A2 LC_RPATH | sed -n -E 's/^[[:space:]]*path (.*) \(offset.*/\1/p'); do
        install_name_tool -delete_rpath "$old" "$1" 2>/dev/null
    done
    install_name_tool -add_rpath "$2" "$1" 2>/dev/null
    codesign -f -s - "$1" 2>/dev/null
}
fix_rpath "$STAGE/bin/llama-server" @executable_path
for lib in $libs; do fix_rpath "$STAGE/bin/$lib" @loader_path; done
cp "$ROOT/scripts/rem5/serve.sh" "$STAGE/serve.sh"
chmod +x "$STAGE/serve.sh"
{
    echo "rem5 $(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet HEAD -- src ggml tools common include 2>/dev/null || echo '+uncommitted') ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD)), installed $(date '+%F %T')"
} > "$STAGE/VERSION"

# the binary runs from its new place (libraries found there, not in the build tree)
if otool -L "$STAGE/bin/llama-server" | grep -q "$BUILD"; then echo "install: absolute build path left in llama-server" >&2; exit 1; fi
DYLD_PRINT_LIBRARIES=1 "$STAGE/bin/llama-server" --version 2>&1 | grep -E "^dyld.*$BUILD" && { echo "install: a library still loads from $BUILD" >&2; exit 1; }
"$STAGE/bin/llama-server" --version >/dev/null 2>&1 || { echo "install: the staged llama-server does not run" >&2; exit 1; }

if [ -d "$DEST" ]; then rm -rf "${DEST%/}.old"; mv "$DEST" "${DEST%/}.old"; fi
mv "$STAGE" "$DEST"
echo "installed: $DEST ($(cat "$DEST/VERSION"))"
