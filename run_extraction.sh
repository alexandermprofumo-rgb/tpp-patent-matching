#!/bin/bash
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY in your environment}"
cd "$(dirname "$0")"
exec venv/bin/python3 extract_find_tpps.py "$@"
