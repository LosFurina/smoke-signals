#!/bin/bash
# 对比片：compare.sh <run_dir> <target.pgm> <out.mp4> <id1:标签:颜色> <id2:标签:颜色> ...
# 左边目标图，右边每位选手的烟雾回放，下方写名字和最终分数；结尾停 2 秒
set -e
RUN="$1"; TG="$2"; OUT="$3"; shift 3
D=$(dirname "$0"); W=$(mktemp -d "${TMPDIR:-/tmp}/cmp.XXXX")
FONT="/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf"; NUMF="/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
ins=(); n=0
ffmpeg -y -loglevel error -i "$TG" -vf "scale=720:720:flags=neighbor,pad=720:820:0:0,drawtext=fontfile=$FONT:text='目标':fontcolor=white:fontsize=44:x=(w-tw)/2:y=740" "$W/target.png"
ins+=(-loop 1 -framerate 30 -t 8.67 -i "$W/target.png"); n=1
for spec in "$@"; do
  IFS=: read id label col <<< "$spec"
  mkdir -p "$W/$id"
  sc=$("$D/smoke" "$RUN/boxes/$id/work/controls.txt" "$TG" --frames "$W/$id" --quiet | awk '{print $2}')
  "$D/render.sh" "$W/$id" "$TG" "$W/$id.mp4" "$col"
  ffmpeg -y -loglevel error -i "$W/$id.mp4" -vf "scale=720:720,tpad=stop_mode=clone:stop_duration=2,pad=720:820:0:0,drawtext=fontfile=$NUMF:text='$label':fontcolor=0x$col:fontsize=44:x=(w-tw)/2-80:y=740,drawtext=fontfile=$NUMF:text='$(printf %.3f $sc)':fontcolor=white:fontsize=44:x=(w-tw)/2+150:y=740:enable='gte(t,6.6)'" -c:v libopenh264 -b:v 8M "$W/$id.lab.mp4"
  ins+=(-i "$W/$id.lab.mp4"); n=$((n+1))
  echo "$id $sc"
done
ffmpeg -y -loglevel error "${ins[@]}" -filter_complex "hstack=inputs=$n,pad=iw+40:ih+40:20:20:color=0x05070a,format=yuv420p" -c:v libopenh264 -b:v 16M -t 8.67 "$OUT"
rm -rf "${W:?}"
