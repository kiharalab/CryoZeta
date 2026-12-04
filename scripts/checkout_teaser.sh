#!/bin/sh
set -eu

checkout=externals/TEASER-plusplus
revision=52a9c52ee7d4c838c5e8a75458c33178be5bfb70
url=https://github.com/MIT-SPARK/TEASER-plusplus.git

if [ ! -e "$checkout" ]; then
    mkdir -p externals
    temporary=$(mktemp -d externals/.teaser-XXXXXX)
    trap 'rm -rf -- "$temporary"' EXIT
    git -C "$temporary" init -q
    git -C "$temporary" remote add origin "$url"
    git -C "$temporary" fetch --depth 1 origin "$revision"
    git -C "$temporary" checkout --detach FETCH_HEAD
    mv -T -- "$temporary" "$checkout"
fi

if [ "$(git -C "$checkout" rev-parse --show-toplevel)" != "$(cd "$checkout" && pwd -P)" ] ||
    [ "$(git -C "$checkout" rev-parse HEAD)" != "$revision" ] ||
    [ -n "$(git -C "$checkout" status --porcelain --untracked-files=no)" ]; then
    printf 'Use an unmodified TEASER++ checkout at %s (%s).\n' "$checkout" "$revision" >&2
    exit 1
fi
