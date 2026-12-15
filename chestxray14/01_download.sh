#!/bin/bash
set -u
DIR="${1:-$HOME/data/chestxray14}"; mkdir -p "$DIR"; cd "$DIR"
URLS=(
https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz
https://nihcc.box.com/shared/static/i28rlmbvmfjbl8p2n3ril0pptcmcu9d1.gz
https://nihcc.box.com/shared/static/f1t00wrtdk94satdfb9olcolqx20z2jp.gz
https://nihcc.box.com/shared/static/0aowwzs5lhjrceb3qp67ahp0rd1l1etg.gz
https://nihcc.box.com/shared/static/v5e3goj22zr6h8tzualxfsqlqaygfbsn.gz
https://nihcc.box.com/shared/static/asi7ikud9jwnkrnkj99jnpfkjdes7l6l.gz
https://nihcc.box.com/shared/static/jn1b4mw4n6lnh74ovmcjb8y48h8xj07n.gz
https://nihcc.box.com/shared/static/tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j.gz
https://nihcc.box.com/shared/static/upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj.gz
https://nihcc.box.com/shared/static/l6nilvfa9cg3s28tqv1qc1olm3gnz54p.gz
https://nihcc.box.com/shared/static/hhq8fkdgvcari67vfhs7ppg2w6ni4jze.gz
https://nihcc.box.com/shared/static/ioqwiy20ihqwyr8pf4c24eazhh281pbu.gz
)
for i in "${!URLS[@]}"; do
  f=$(printf "images_%03d.tar.gz" $((i+1)))
  echo "== $f"
  curl -L -C - --retry 5 --retry-delay 10 -o "$f" "${URLS[$i]}"
done
echo; echo "== check (each archive should be > 1 GB)"
for f in images_*.tar.gz; do
  sz=$(stat -f%z "$f" 2>/dev/null || stat -c%s "$f")
  if [ "$sz" -lt 1000000000 ]; then echo "  [incomplete] $f ($sz bytes): download it manually from the NIH Box images folder"; else echo "  OK $f"; fi
done
for f in Data_Entry_2017_v2020.csv train_val_list.txt test_list.txt; do
  [ -f "$f" ] && echo "  OK $f" || echo "  [missing] $f: download it from the NIH Box folder into this directory"
done
