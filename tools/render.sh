#!/bin/bash
# 烟雾回放上色：render.sh <frames_dir> <target.pgm> <out.mp4> [颜色 hex，默认 9fe8ff]
# 灰度密度 → 1024×1024 彩色烟加辉光；目标形状的轮廓暗暗地叠在底下
set -e
FR="$1"; TG="$2"; OUT="$3"; C="${4:-9fe8ff}"
r=$(awk "BEGIN{printf \"%.3f\",$((16#${C:0:2}))/255}"); g=$(awk "BEGIN{printf \"%.3f\",$((16#${C:2:2}))/255}"); b=$(awk "BEGIN{printf \"%.3f\",$((16#${C:4:2}))/255}")
ffmpeg -y -loglevel error -framerate 30 -i "$FR/f%03d.pgm" -framerate 30 -loop 1 -i "$TG" -filter_complex "\
[0:v]format=gray,scale=1024:1024:flags=bicubic,format=gbrp,lutrgb=r=val*$r:g=val*$g:b=val*$b,split[a][b];\
[b]gblur=sigma=20,lutrgb=r=val*0.7:g=val*0.7:b=val*0.7[gl];[a][gl]blend=all_mode=screen[smoke];\
[1:v]format=gray,scale=1024:1024:flags=neighbor,edgedetect=low=0.1:high=0.3,gblur=sigma=1.2,format=gbrp,lutrgb=r=val*0.35:g=val*0.35:b=val*0.45[edge];\
[smoke][edge]blend=all_mode=screen:shortest=1,format=yuv420p[out]" -map "[out]" -frames:v 200 -c:v libopenh264 -b:v 8M "$OUT"
