#!/usr/bin/env bash
# scripts/rerun_All_evals.sh
# A lancer depuis la racine de chaque repo (cd repoX && ./scripts/rerun_All_evals.sh [dossier])
# Variable FORCE_RERUN=1 : ignore les rapports existants et refait tout.

BASE_DIR="${1:-agent_env}"
WORKERS="${SWE_BENCH_WORKERS:-2}"   # par instance : total = WORKERS x nb d'instances
FORCE_RERUN="${FORCE_RERUN:-0}"
MAX_RETRIES=2
COUNTER=0
REUSED=0
RERUN=0

# Identifiant unique de ce repo (base sur le chemin absolu du repertoire courant)
REPO_ID=$(pwd -P | md5sum | cut -c1-8)
LOCK_FILE="/tmp/swebench_docker_restart.lock"

export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Supprime uniquement les conteneurs de CE repo (le RUN_ID contient REPO_ID)
cleanup_my_containers() {
    docker ps -aq --filter "name=${1:-$REPO_ID}" | xargs -r docker rm -f >/dev/null 2>&1 || true
}

trap 'echo -e "\n[$REPO_ID] Arret manuel."; cleanup_my_containers; exit 130' INT TERM

# Redemarre Docker seulement s'il est reellement mort, sous verrou
ensure_docker_healthy() {
    docker info >/dev/null 2>&1 && return 0
    (
        flock -x 200
        if ! docker info >/dev/null 2>&1; then
            echo "[$REPO_ID] Demon Docker indisponible. Redemarrage sous verrou..."
            sudo -n systemctl restart docker >/dev/null 2>&1 || systemctl restart docker >/dev/null 2>&1 || true
            sleep 10
        fi
    ) 200>"$LOCK_FILE"
    if ! docker info >/dev/null 2>&1; then
        echo "[$REPO_ID] Demon Docker toujours indisponible."
        exit 1
    fi
}

# Affiche VALID ou INVALID pour un rapport d'evaluation
check_report() {
    python3 - "$1" <<'EOF' 2>/dev/null
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict) or "submitted_instances" not in d:
        print("INVALID"); sys.exit()
    infra = d.get("infra_failure_instances", 0)
    sub = d.get("submitted_instances", 0)
    comp = d.get("completed_instances", 0)
    empty = d.get("empty_patch_instances", 0)
    if infra == 0 and (comp > 0 or (sub > 0 and empty >= sub)):
        print("VALID")
    else:
        print("INVALID")
except Exception:
    print("INVALID")
EOF
}

# Liste tous les rapports candidats d'un dossier agent (nom quelconque)
list_reports() {
    find "$1" -maxdepth 1 -type f -name "*.json" \
        ! -name "preds.json" ! -name "*.traj.json" 2>/dev/null
}

TOTAL_AGENTS=$(find "$BASE_DIR" -maxdepth 2 -name "preds.json" | wc -l)

echo "======================================================"
echo "EVALUATIONS SWE-BENCH  [repo: $REPO_ID]"
echo "Repertoire : $(pwd -P)/$BASE_DIR"
echo "Agents     : $TOTAL_AGENTS"
echo "Workers    : $WORKERS"
echo "Force rerun: $FORCE_RERUN"
echo "======================================================"

ensure_docker_healthy
cleanup_my_containers

for AGENT_DIR in "$BASE_DIR"/agent_env_user_*; do
    [ -d "$AGENT_DIR" ] || continue
    [ -f "$AGENT_DIR/preds.json" ] || continue

    DIR_NAME=$(basename "$AGENT_DIR")
    SAFE_RUN_ID="${REPO_ID}_$(echo "$DIR_NAME" | tr ':' '_')"
    COUNTER=$((COUNTER + 1))

    # Reutilisation d'un rapport existant valide (quel que soit son nom)
    if [ "$FORCE_RERUN" != "1" ]; then
        VALID_REPORT=""
        while IFS= read -r REPORT; do
            [ -n "$REPORT" ] || continue
            if [ "$(check_report "$REPORT")" = "VALID" ]; then
                VALID_REPORT="$REPORT"
                break
            fi
        done < <(list_reports "$AGENT_DIR")

        if [ -n "$VALID_REPORT" ]; then
            echo "[$REPO_ID | $COUNTER/$TOTAL_AGENTS] Rapport valide conserve : $DIR_NAME ($(basename "$VALID_REPORT"))"
            REUSED=$((REUSED + 1))
            continue
        fi
    fi

    # Pas de rapport valide : on supprime les anciens (invalides) et on relance
    while IFS= read -r OLD; do
        [ -n "$OLD" ] && rm -f "$OLD"
    done < <(list_reports "$AGENT_DIR")

    echo "======================================================"
    echo "[$REPO_ID | $COUNTER/$TOTAL_AGENTS] Evaluation : $DIR_NAME"
    RERUN=$((RERUN + 1))

    RETRY=0
    SUCCESS=false

    ABS_AGENT_DIR="$(cd "$AGENT_DIR" && pwd -P)"
    ABS_PREDS="$ABS_AGENT_DIR/preds.json"

    while [ "$RETRY" -le "$MAX_RETRIES" ]; do
        ensure_docker_healthy
        cleanup_my_containers "$SAFE_RUN_ID"

        # Repertoire de travail isole pour cette evaluation (cree par l'utilisateur courant)
        WORK_DIR="$(pwd -P)/.swebench_work/$SAFE_RUN_ID"
        mkdir -p "$WORK_DIR"

        if ( cd "$WORK_DIR" && python -m swebench.harness.run_evaluation \
                --dataset_name SWE-bench/SWE-bench_Lite \
                --split test \
                --predictions_path "$ABS_PREDS" \
                --run_id "$SAFE_RUN_ID" \
                --max_workers "$WORKERS" ); then

            mv "$WORK_DIR"/*"$SAFE_RUN_ID".json "$ABS_AGENT_DIR/" 2>/dev/null

            NEW_REPORT=$(find "$ABS_AGENT_DIR" -maxdepth 1 -type f -name "*$SAFE_RUN_ID.json" | head -n 1)
            if [ -n "$NEW_REPORT" ] && [ "$(check_report "$NEW_REPORT")" = "VALID" ]; then
                SUCCESS=true
                break
            fi
            echo "[$REPO_ID] Rapport absent ou invalide (erreurs d'infra). Relance..."
            [ -n "$NEW_REPORT" ] && rm -f "$NEW_REPORT"
        else
            echo "[$REPO_ID] Crash d'evaluation (tentative $((RETRY + 1))/$((MAX_RETRIES + 1)))"
        fi

        RETRY=$((RETRY + 1))
        cleanup_my_containers "$SAFE_RUN_ID"
        sleep 8
    done

    if [ "$SUCCESS" = false ]; then
        echo "[$REPO_ID] Echec persistant pour $DIR_NAME apres $MAX_RETRIES relances."
    fi

    cleanup_my_containers "$SAFE_RUN_ID"
    sleep 2
done

echo "======================================================"
cleanup_my_containers
echo "[$REPO_ID] Termine : $COUNTER agents, $REUSED reutilises, $RERUN evalues."
