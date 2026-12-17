#!/bin/bash
# Desaloca a VM se nao houver mais trabalho: nem na fila deste repositorio, nem outro executor (ex.: jarvis-vm) ocupado.
# Uso (ultimo passo de um job na VM, com GH_TOKEN e GITHUB_RUN_ID no ambiente): bash patch/desligar_se_vazio.sh
N=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs?per_page=30" --jq "[.workflow_runs[] | select((.status==\"queued\" or .status==\"in_progress\" or .status==\"waiting\") and .id != $GITHUB_RUN_ID)] | length" 2>/dev/null || echo 1)
W=$(pgrep -fc "Runner.Worker" || echo 0)
echo "Pendentes neste repositorio (fora este): $N; Runner.Worker rodando na VM (inclui este): $W"
if [ "$N" != "0" ] || [ "$W" -gt 1 ]; then echo "Ainda ha trabalho; VM continua ligada."; exit 0; fi
command -v az >/dev/null || curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash >/dev/null
az login --identity --allow-no-subscriptions -o none || { echo "Sem identidade gerenciada: nao deu para desligar."; exit 0; }
ID=$(curl -s -H Metadata:true "http://169.254.169.254/metadata/instance/compute?api-version=2021-02-01" | python3 -c "import sys,json;print(json.load(sys.stdin)['resourceId'])")
az vm deallocate --ids "$ID" --no-wait && echo "Pedido de desligamento enviado ao Azure."
