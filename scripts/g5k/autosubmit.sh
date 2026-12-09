#!/usr/bin/env bash
# Submit the Aulvero v1 reservation (a deploy job: see job_v1.sh) as soon as OAR accepts it.
#
#   nohup scripts/g5k/autosubmit.sh '2026-12-10 19:00:00' > ~/aulvero-logs/autosubmit.log 2>&1 &
#
# OAR allows at most 2 *waiting* advance reservations per user, so a request can be refused
# until an earlier reservation starts. This retries every RETRY_S seconds until 30 min before
# <start>, trying 7 nodes first and fewer if some are already taken. It never submits twice:
# it stops as soon as a job named aulvero-v1 exists.
set -uo pipefail
START="$1"
NAME="${NAME:-aulvero-v1}"
WALLTIME="${WALLTIME:-14:00:00}"
RETRY_S="${RETRY_S:-300}"
SCRIPT="$HOME/aulvero-train/scripts/g5k/job_v1.sh"
mkdir -p "$HOME/aulvero-logs"
give_up=$(( $(date -d "$START" +%s) - 1800 ))
echo "[$(date '+%F %T')] reserving larochette for $START ($WALLTIME), retrying until $(date -d @$give_up '+%F %T')"
while (( $(date +%s) < give_up )); do
  if oarstat -u "$USER" -f 2>/dev/null | grep -q "name = $NAME\$"; then
    echo "[$(date '+%F %T')] a job named $NAME exists: done"; oarstat -u "$USER" | grep -i aulvero; exit 0
  fi
  for hosts in ${HOSTS_TRY:-7 6 5 4}; do
    out=$(oarsub -t deploy -q default -p "cluster='larochette'" -l "host=$hosts,walltime=$WALLTIME" \
      -r "$START" -n "$NAME" \
      -O "$HOME/aulvero-logs/$NAME.%jobid%.out" -E "$HOME/aulvero-logs/$NAME.%jobid%.err" "$SCRIPT" 2>&1)
    echo "[$(date '+%F %T')] host=$hosts: $(echo "$out" | tail -n 2 | tr '\n' ' ')"
    # OAR prints OAR_JOB_ID= before validating an advance reservation; only "--> OK" means accepted.
    if echo "$out" | grep -q "OAR_JOB_ID=" && ! echo "$out" | grep -q -- "--> KO"; then
      echo "submitted with $hosts nodes"; exit 0
    fi
    echo "$out" | grep -q "more than 2 waiting reservations" && break  # not yet: retry later
  done
  sleep "$RETRY_S"
done
echo "[$(date '+%F %T')] gave up"; exit 1
