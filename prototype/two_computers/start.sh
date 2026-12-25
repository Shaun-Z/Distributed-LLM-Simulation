#!/bin/sh
# Starts a home on this computer (macOS or Linux). Everything stays in this folder:
# deleting the folder removes it all. Asks for no password and changes no settings.
set -eu
umask 077
cd -- "$(dirname -- "$0")"
chmod 700 .
chmod 600 ./*.secret

if [ ! -f env/ready ]; then
    echo "Preparing (only the first time) ..."
    rm -rf env
    if command -v uv >/dev/null 2>&1; then
        UV_NO_CONFIG=1 UV_CACHE_DIR="$PWD/cache" UV_PYTHON_INSTALL_DIR="$PWD/python"
        export UV_NO_CONFIG UV_CACHE_DIR UV_PYTHON_INSTALL_DIR
        uv --quiet venv --python ">=3.11.4" env
        uv --quiet pip install --python env/bin/python --require-hashes --only-binary :all: \
            -r requirements.txt
        rm -rf cache
    else
        found=
        for python in python3.14 python3.13 python3.12 python3.11 python3; do
            if "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11, 4))' 2>/dev/null; then
                found=$python
                break
            fi
        done
        if [ -z "$found" ]; then
            echo "This needs Python 3.11 or newer, or the program uv. Neither was found."
            echo "Nothing was started or installed."
            exit 1
        fi
        "$found" -m venv env
        env/bin/python -I -m pip --quiet --isolated --disable-pip-version-check --no-cache-dir \
            install --require-hashes --only-binary :all: -r requirements.txt
    fi
    touch env/ready
fi
exec env/bin/python -I second.py "$@"
