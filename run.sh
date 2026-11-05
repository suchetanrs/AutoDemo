#!/usr/bin/env bash
# Thin entry point: every mode lives in tools/run.sh (modes listed in its header).
exec "$(dirname "$0")/tools/run.sh" "$@"
