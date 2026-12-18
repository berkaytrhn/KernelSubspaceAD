#!/usr/bin/env bash
# Start (or resume) the study on this pod in a tmux session, so it survives a closed SSH window.
#
#     POD=pod1 bash extension/pod/start_run.sh                    # everything required for MVTec
#     POD=pod2 bash extension/pod/start_run.sh --shard 2/3        # one third of the categories
#     POD=pod1 bash extension/pod/start_run.sh --dataset visa     # optional VisA run
#
# Any option is passed to extension/run.py. Finished rows are skipped, so running this again
# after a crash or a pod restart continues where the run stopped.
#     tmux attach -t ksad      watch it (leave with Ctrl-b d)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-python3}"
POD="${POD:-pod1}"
SESSION="${SESSION:-ksad}"
CMD="cd '$REPO' && $PY extension/run.py --pod '$POD' $*; echo; echo 'run.py ended; this window stays open'; exec bash"

if command -v tmux >/dev/null 2>&1; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' is already running: tmux attach -t $SESSION"
    exit 1
  fi
  tmux new-session -d -s "$SESSION" "$CMD"
  echo "started in tmux session '$SESSION': tmux attach -t $SESSION"
else
  mkdir -p "$REPO/extension_results/final/pods/$POD"
  nohup bash -c "$CMD" > "$REPO/extension_results/final/pods/$POD/nohup.out" 2>&1 &
  echo "started with nohup (pid $!); output in extension_results/final/pods/$POD/nohup.out"
fi
echo "progress: extension_results/final/pods/$POD/study_status.md and heartbeat.json"
