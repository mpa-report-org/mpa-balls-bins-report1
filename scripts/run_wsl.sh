#!/bin/bash
# Run a Python module/script of this repo with the Linux venv (WSL or Linux).
#   bash scripts/run_wsl.sh -m countones.accuracy_experiments main
# From Windows:  wsl -d Ubuntu -- bash "/mnt/c/.../scripts/run_wsl.sh" -m countones.performance_experiments
cd "$(dirname "$0")/.."
VENV="${COUNTONES_VENV:-$HOME/venvs/countones}"
export PYSPARK_PYTHON="$VENV/bin/python"
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-17-openjdk-amd64}"
exec "$VENV/bin/python" -u "$@"
