#!/bin/sh
# Runs homes.py with a Python of its own. The first time, it gets uv, which gets Python and the
# packages. All of it stays in this folder. No administrator rights, no change of settings.
set -eu
umask 077
cd -- "$(dirname -- "$0")"
VERSION=0.14.0
case "$(uname -s) $(uname -m)" in
"Darwin arm64")
    kind=aarch64-apple-darwin
    sum=9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1 ;;
"Linux x86_64")
    kind=x86_64-unknown-linux-musl
    sum=faea6f7a44be208b108a0356a889cad02491e558920276c8622cf8c9d2caca08 ;;
"Linux aarch64")
    kind=aarch64-unknown-linux-musl
    sum=b2e6fd5c9810c7a510850c23d53b673c46c38cbdf88c20c20a4e2f2fcc6c699c ;;
*)
    echo "这台电脑不能用：需要 Apple 芯片的 Mac，或者 64 位的 Linux。什么都没有安装。"
    exit 1 ;;
esac
if [ ! -f env/ready ]; then
    echo "第一次运行：正在把 Python 下载到这个文件夹（约 60 MB）……"
    trap 'echo "没有成功。请检查网络和磁盘空间，然后把同一行命令再运行一次。"' EXIT
    rm -rf env tools
    mkdir tools
    from=https://github.com/astral-sh/uv/releases/download/$VERSION/uv-$kind.tar.gz
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 -o tools/uv.tar.gz "$from"
    else
        wget -q -O tools/uv.tar.gz "$from"
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        found=$(sha256sum tools/uv.tar.gz)
    else
        found=$(shasum -a 256 tools/uv.tar.gz)
    fi
    if [ "${found%% *}" != "$sum" ]; then
        trap - EXIT
        rm -rf tools
        echo "下载的文件不对，已经删除。请再试一次；如果还是这样，请告诉邀请你的人。"
        exit 1
    fi
    tar -xzf tools/uv.tar.gz -C tools --strip-components 1
    export UV_NO_CONFIG=1 UV_CACHE_DIR="$PWD/tools/cache" UV_PYTHON_INSTALL_DIR="$PWD/python"
    tools/uv --quiet venv --managed-python --python 3.12.16 env
    tools/uv --quiet pip install --python env/bin/python --require-hashes \
        --only-binary :all: -r requirements.txt
    rm -rf tools
    touch env/ready
    trap - EXIT
fi
exec env/bin/python -I homes.py "$@"
