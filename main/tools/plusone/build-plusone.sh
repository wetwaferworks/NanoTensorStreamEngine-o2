#!/bin/sh
# Build the plus-one pack tools (pure C), Linux.
# This wrapper only forwards to the Makefile in this folder, which lists
# every compile command the build runs. See BUILDING.md in this folder.
# Output goes to build/plusone/ (ignored by git).
set -e
cd "$(dirname "$0")"
make "$@"
