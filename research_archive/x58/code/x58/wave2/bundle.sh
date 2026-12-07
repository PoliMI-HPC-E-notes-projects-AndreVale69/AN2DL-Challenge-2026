#!/usr/bin/env bash
set -euo pipefail
cd /home/andre/AN2DL-X58/outputs/runs/x58/wave2
name=$1
case "$name" in fold4) src=fold4;; shared|matched|baseline) src=oof/$name;; *) exit 2;; esac
tar -czf "transfer/$name.tar.gz.tmp" "$src"
mv "transfer/$name.tar.gz.tmp" "transfer/$name.tar.gz"
(cd transfer; sha256sum "$name.tar.gz" > "$name.sha256.tmp"; mv "$name.sha256.tmp" "$name.sha256")
