#!/usr/bin/env bash
set -e

for python in .venv/bin/python .venv/Scripts/python.exe runtime/python.exe; do
    [[ -x "$python" ]] && exec "$python" -X utf8 -m demo --open "$@"
done

echo '未找到 Python 虚拟环境，请按 README.md 配置。' >&2
exit 1
