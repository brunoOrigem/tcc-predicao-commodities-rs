#!/usr/bin/env bash
# Roda as Etapas 1, 2 e 3 dos experimentos da LSTM, em ordem, com arroz e trigo em paralelo.
# Pode ser reiniciado a qualquer momento: cada script pula o que já está gravado.
# Uso (na pasta do TCC):  bash models/experimentos/rodar_experimentos.sh
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2
EXP=models/outputs/experimentos

etapa () {
  local n=$1
  echo "=== Etapa $n — início $(date '+%d/%m %H:%M') ==="
  local LOG=$EXP/etapa$n; mkdir -p "$LOG"
  python -u models/experimentos/experimentos_lstm.py --etapa "$n" --cultura arroz >> "$LOG/etapa${n}_log_arroz.txt" 2>&1 & local p1=$!
  python -u models/experimentos/experimentos_lstm.py --etapa "$n" --cultura trigo >> "$LOG/etapa${n}_log_trigo.txt" 2>&1 & local p2=$!
  wait $p1; local r1=$?
  wait $p2; local r2=$?
  if [ $r1 -ne 0 ] || [ $r2 -ne 0 ]; then
    echo "Etapa $n terminou com erro (arroz=$r1, trigo=$r2). Veja $LOG/etapa${n}_log_*.txt"; exit 1
  fi
  python -u models/experimentos/experimentos_resumo.py --etapa "$n" > "$LOG/etapa${n}_log_resumo.txt" 2>&1 || { echo "Erro no resumo da etapa $n"; exit 1; }
  echo "=== Etapa $n — concluída $(date '+%d/%m %H:%M') ==="
}

etapa 1
etapa 2
etapa 3
echo "Todas as etapas concluídas."
