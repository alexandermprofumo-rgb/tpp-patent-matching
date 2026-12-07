#!/bin/bash
# run_chain.sh — Full expansion chain: Pass 1 → Pass 2 → FAISS rebuild
# Pass 1: finishes original 86 needs (3 remaining)
# Pass 2: expands 28 sub-needs (who_tpp_needs_expanded.json)
# Then rebuilds FAISS index

set -e
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY in your environment}"
cd "$(dirname "$0")"

echo "========================================="
echo "PASS 1: Original 86 needs (3 remaining)"
echo "========================================="
venv/bin/python3 -u corpus_expander_v3.py

echo ""
echo "========================================="
echo "PASS 2: Sub-needs (28 remaining)"
echo "========================================="
sed -i '' 's|NEEDS_PATH       = Path("who_tpp_needs.json")|NEEDS_PATH       = Path("who_tpp_needs_expanded.json")|' corpus_expander_v3.py
venv/bin/python3 -u corpus_expander_v3.py >> outputs/expansion_run4.log 2>&1

echo ""
echo "========================================="
echo "FAISS REBUILD"
echo "========================================="
venv/bin/python3 -u step1_rebuild_faiss.py

echo ""
echo "All done. Run step10_runner.py next."
