#!/bin/bash
# Local foreground launch; no background daemon or installation.
set -e
cd -- "$(dirname -- "$0")"
if [[ ! -x ".venv/bin/python" ]]; then
    printf '%s\n' "The prepared core virtual environment is missing. See README.md."
    exit 1
fi
exec ".venv/bin/python" local_deploy.py launch
