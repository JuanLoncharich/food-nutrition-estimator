#!/bin/bash
# Logs machine health every 60 s while a training process runs. If the CPU reaches 100 °C or the
# GPU 90 °C for 3 samples in a row, it stops the training (runs are resumable) and exits with 2.
# usage: scripts/health_watch.sh <log file> <training pid> <pkill pattern for the training python>
LOG=$1; PID=$2; PATTERN=$3
hot=0
while kill -0 "$PID" 2>/dev/null; do
  cpu=$(sensors k10temp-pci-00c3 2>/dev/null | grep -oP 'Tctl:\s+\+\K[0-9.]+')
  ram=$(sensors spd5118-i2c-5-50 2>/dev/null | grep -oP 'temp1:\s+\+\K[0-9.]+')
  IFS=', ' read -r gt gp gu <<< "$(nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu --format=csv,noheader,nounits)"
  avail=$(free -m | awk '/Mem:/{print $7}')
  disk=$(df --output=pcent / | tail -1 | tr -d ' ')
  echo "$(date +%H:%M:%S) cpu=${cpu}C ram=${ram}C gpu=${gt}C ${gp}W util=${gu}% mem_avail=${avail}MB disk=${disk}" >> "$LOG"
  if [ "${cpu%.*}" -ge 100 ] || [ "$gt" -ge 90 ]; then hot=$((hot + 1)); else hot=0; fi
  if [ "$hot" -ge 3 ]; then
    echo "$(date +%H:%M:%S) ALERT: overheating 3 min in a row, stopping training" >> "$LOG"
    pkill -f "$PATTERN"; kill "$PID" 2>/dev/null
    exit 2
  fi
  sleep 60
done
echo "$(date +%H:%M:%S) training process ended" >> "$LOG"
