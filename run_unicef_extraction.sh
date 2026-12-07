#!/bin/bash
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY in your environment}"
cd "$(dirname "$0")"
venv/bin/python3 -u extract_unicef_tpps.py "$@"
