#!/usr/bin/env bash
# 공부 폴더별 가상환경(.venv) 생성 + 패키지 설치 + Jupyter 커널 등록
#
#   ./setup_env.sh Transformer_study      # 폴더 하나
#   ./setup_env.sh                        # requirements.txt 가 있는 모든 폴더
#   ./setup_env.sh --recreate GPT-1       # 기존 .venv 지우고 새로 생성
#
# 폴더를 옮기거나 이름을 바꾸면 .venv 안의 경로가 깨지므로 --recreate 로 다시 만들면 된다.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-/opt/homebrew/opt/python@3.14/bin/python3.14}"
command -v "$PYTHON" >/dev/null || PYTHON=python3

RECREATE=0
if [[ "${1:-}" == "--recreate" ]]; then RECREATE=1; shift; fi

if [[ $# -gt 0 ]]; then
  DIRS=("$@")
else
  DIRS=()
  for req in "$ROOT"/*/requirements.txt; do DIRS+=("$(basename "$(dirname "$req")")"); done
fi

for name in "${DIRS[@]}"; do
  dir="$ROOT/${name%/}"
  [[ -f "$dir/requirements.txt" ]] || { echo "!! $dir/requirements.txt 없음, 건너뜀"; continue; }
  echo "==> $name"

  if [[ $RECREATE -eq 1 && -d "$dir/.venv" ]]; then rm -rf "$dir/.venv"; fi
  [[ -d "$dir/.venv" ]] || "$PYTHON" -m venv --prompt "${name%/}" "$dir/.venv"

  py="$dir/.venv/bin/python"
  "$py" -m pip install -q --upgrade pip
  "$py" -m pip install -q -r "$dir/requirements.txt"
  "$py" -m pip install -q ipykernel

  # 커널 이름: 폴더명 소문자 (예: transformer_study, gpt-1)
  kernel="$(echo "${name%/}" | tr '[:upper:]' '[:lower:]')"
  "$py" -m ipykernel install --user --name "$kernel" --display-name "Python ($name)" >/dev/null
  echo "    venv  : $dir/.venv ($("$py" --version))"
  echo "    kernel: Python ($name)"
done
