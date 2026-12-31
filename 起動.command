#!/bin/bash
# Mac 用の起動ファイル。Windows の 起動.bat と同じことをする。改行は LF のままにすること。
# 初回と、requirements.lock が変わった後: ライブラリを .venv に入れる。それ以外: すぐ起動する。

cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python

fail() {
    echo
    echo "[エラー] $1"
    shift
    printf '%s\n' "$@"
    echo
    exit 1
}

# 固定した版のライブラリ(numpy、PySide6)が対応しているのは、Python 3.12〜3.14
usable() {
    "$1" -c 'import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 14))' >/dev/null 2>&1
}

find_python() {
    local v dir p
    for v in 3.13 3.14 3.12; do
        for dir in "/Library/Frameworks/Python.framework/Versions/$v/bin" /opt/homebrew/bin /usr/local/bin; do
            p="$dir/python$v"
            if [ -x "$p" ] && usable "$p"; then echo "$p"; return 0; fi
        done
    done
    p="$(command -v python3)"
    # /usr/bin/python3 は古い。開発ツールがない Mac では、動かすとインストールの案内が出てしまう
    if [ -n "$p" ] && [ "$p" != /usr/bin/python3 ] && usable "$p"; then echo "$p"; return 0; fi
    return 1
}

# 準備の最後に requirements.lock を .venv へ写す。同じ中身なら、準備は済んでいる。
# Python 本体が消されたり入れ替わったりしていないかも、動かして確かめる
if ! cmp -s requirements.lock .venv/requirements.lock || ! usable "$PY"; then
    echo "============================================================"
    echo " 準備をしています(初回と、アプリの更新の後だけ)。数分かかることがあります。"
    echo " 必要なライブラリを、インターネットから入れています。"
    echo "============================================================"
    echo

    if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 15 ]; then
        fail "macOS 15 以降が必要です。"
    fi
    if ! usable "$PY"; then
        BASE="$(find_python)" || fail "このアプリで使える Python(3.12、3.13、3.14)が見つかりませんでした。" \
            "3.15 以降は新しすぎて、必要なライブラリがまだ対応していないので使えません。" \
            "https://www.python.org/downloads/macos/ から Python 3.14 を入れてから、" \
            "もう一度このファイルをダブルクリックしてください。ほかの版の Python は、残したままでかまいません。"
        "$BASE" -m venv --clear .venv || fail "準備に失敗しました。上に出ている理由を確かめてください。"
    fi
    "$PY" -m pip install --disable-pip-version-check --only-binary :all: -r requirements.lock &&
        "$PY" -m pip install --disable-pip-version-check -e . &&
        cp requirements.lock .venv/requirements.lock ||
        fail "準備に失敗しました。上に出ている理由を確かめてください。" \
            "インターネットにつながっているかを確かめて、もう一度ダブルクリックしてください。"
fi

# pip が記録した src の場所は、フォルダを移すと無くなるので、今の場所を渡す。
# ターミナルのウィンドウを閉じてもアプリが終わらないように、切り離して起動する
export PYTHONPATH="$PWD/src"
APP=$("$PY" -c 'import subprocess, sys
n = subprocess.DEVNULL
print(subprocess.Popen([sys.executable, "-m", "filmscan135", *sys.argv[1:]], stdin=n, stdout=n, stderr=n, start_new_session=True).pid)' "$@") ||
    fail "起動に失敗しました。"
echo "起動しました。"

# ここから先は、ターミナルのウィンドウを閉じるため。ほかの所から動かしたときは、しない
[ "$TERM_PROGRAM" = Apple_Terminal ] && [ -t 0 ] && [ -t 1 ] || exit 0

# アプリが画面に出る(macOS にアプリとして登録される)まで待つ。長くても60秒
for _ in $(seq 120); do
    kill -0 "$APP" 2>/dev/null || break
    [ -n "$(lsappinfo find pid="$APP" 2>/dev/null)" ] && break
    sleep 0.5
done
sleep 1

# このスクリプトが動いている間に閉じると確認が出るので、切り離した処理が、終わるのを待ってから閉じる。
# 自分で開いたターミナルから動かしたときは、シェルが残って待ち切れないので、閉じない
"$PY" -c 'import subprocess, sys
n = subprocess.DEVNULL
subprocess.Popen(["/bin/bash", "-c", sys.argv[1], "_", sys.argv[2]], stdin=n, stdout=n, stderr=n, start_new_session=True)' '
for _ in $(seq 20); do
    if [ -z "$(ps -t "${1#/dev/}" -o pid=)" ]; then
        exec osascript -e "on run argv" -e "tell application \"Terminal\"" -e "repeat with w in (get windows)" \
            -e "try" -e "if (count tabs of w) is 1 and tty of tab 1 of w is (item 1 of argv) then" \
            -e "close w" -e "return" -e "end if" -e "end try" -e "end repeat" -e "end tell" -e "end run" "$1"
    fi
    sleep 0.25
done' "$(tty)"
exit 0
