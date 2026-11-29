# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

ARG PACKAGE_SOURCE=official
RUN <<'SH'
set -eu
sources=/etc/apt/sources.list.d/debian.sources
sed -i 's|http://deb.debian.org|https://deb.debian.org|g' "$sources"
install_packages() {
    apt-get -o APT::Update::Error-Mode=any update && \
        apt-get install -y --no-install-recommends \
            ca-certificates curl libegl1 libgl1 libglib2.0-0 libgomp1 \
            libvulkan1 libx11-6 libxcursor1 libxi6 libxinerama1 libxkbcommon0 libxrandr2
}
case "$PACKAGE_SOURCE" in
    mirror)
        sed -i 's|https://deb.debian.org|https://mirrors.ustc.edu.cn|g' "$sources"
        if ! install_packages; then
            sed -i 's|https://mirrors.ustc.edu.cn|https://deb.debian.org|g' "$sources"
            install_packages
        fi
        ;;
    official) install_packages ;;
    *) printf '%s\n' 'PACKAGE_SOURCE must be official or mirror' >&2; exit 2 ;;
esac
rm -rf /var/lib/apt/lists/*
groupadd --gid 1000 microduck
useradd --uid 1000 --gid 1000 --create-home microduck
SH

WORKDIR /opt/microduck-course
ENV MICRODUCK_COURSE_ROOT=/opt/microduck-course \
    COURSE_PYTHON=/opt/microduck-course/upstream/MotrixLab/.venv/bin/python \
    PATH=/opt/microduck-course/upstream/MotrixLab/.venv/bin:$PATH \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY install.sh pyproject.toml THIRD_PARTY_NOTICES.md ./
COPY upstream/ ./upstream/
COPY src/ ./src/
COPY tools/ ./tools/
COPY configs/ ./configs/
COPY models/ ./models/
COPY policies/ ./policies/

RUN --mount=type=cache,target=/root/.cache/uv \
    case "$PACKAGE_SOURCE" in \
        official) set -- --official ;; \
        mirror) set -- ;; \
        *) printf '%s\n' 'PACKAGE_SOURCE must be official or mirror' >&2; exit 2 ;; \
    esac \
    && UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never sh install.sh --gpu cuda "$@" \
    && .venv-tools/uv pip check --python "$COURSE_PYTHON" \
    && rm -f .venv-tools/uv \
    && "$COURSE_PYTHON" -c 'import torch; assert torch.version.cuda == "12.8", torch.__version__' \
    && rm -f outputs/local_tutorial/environment_check.json \
    && install -d -o microduck -g microduck outputs outputs/local_tutorial submissions

ENV NUMBA_CACHE_DIR=/tmp/microduck-numba
USER microduck
RUN --network=none python - <<'PY'
import os
import tempfile

from microduck_course.config import load_settings, project_root
from microduck_course.runtime import runtime_probe

with tempfile.TemporaryDirectory(prefix="microduck-build-") as build_cache:
    os.environ["NUMBA_CACHE_DIR"] = build_cache
    root = project_root()
    settings = load_settings(root, "configs/classroom.yaml", "configs/experiment.yaml")
    print(runtime_probe(root, settings))
PY

CMD ["sh", "tools/lesson.sh", "check"]
