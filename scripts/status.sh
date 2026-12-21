#!/bin/sh
# Live progress view. Run:  sh ~/bioasq-verify/scripts/status.sh   (Ctrl+C to stop)
cd "$(dirname "$0")/.." || exit 1
while true; do
  clear
  echo "bioasq-verify status  —  $(date '+%a %d %b %H:%M:%S')"
  echo "=================================================="
  echo "Outputs (lines = finished calls):"
  for f in $(ls -t outputs/*.jsonl 2>/dev/null); do
    n=$(wc -l < "$f" | tr -d ' ')
    age=$(( $(date +%s) - $(stat -f %m "$f") ))
    if [ $age -lt 60 ]; then st="● RUNNING"; else st="  done/idle ($((age/60)) min ago)"; fi
    printf "  %-34s %6s   %s\n" "$(basename "$f" .jsonl)" "$n" "$st"
  done
  echo
  echo "Model in memory:"
  ollama ps 2>/dev/null | tail -n +2 | awk '{printf "  %s  (%s %s)\n", $1, $3, $4}'
  echo
  echo "Memory: $(memory_pressure 2>/dev/null | tail -1 | sed 's/System-wide memory //')"
  if [ -f annotation/claims_to_label.csv ]; then
    lab=$(.venv/bin/python -c "import csv;r=list(csv.DictReader(open('annotation/claims_to_label.csv')));print(sum(bool(x['label']) for x in r),'/',len(r))" 2>/dev/null)
    echo "Your labels: $lab"
  fi
  echo
  echo "Last results file: $(ls -t results/*.json 2>/dev/null | head -1)"
  sleep 5
done
