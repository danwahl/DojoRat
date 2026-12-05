#!/usr/bin/env bash
# Tile an episode's eval cameras into one video: head on top, left and right wrist below.
# Usage: rat_cams.sh RUN_ID OUT.mp4 [EPISODE]  (EPISODE counts a cell's layouts from 0; default 0)
set -euo pipefail
. "$(dirname "$0")/env.sh"
d=$(ls -d "${DOJORAT_DATA}"/eval_result/RoboDojo/*/*/arx_x5/*/"$1" | head -1)
e=$(printf 'episode_%07d' "${3:-0}")
ffmpeg -loglevel error -y -i "$d/${e}"_cam_head_*.mp4 -i "$d/${e}"_cam_left_wrist_*.mp4 -i "$d/${e}"_cam_right_wrist_*.mp4 \
  -filter_complex "[1][2]hstack,scale=640:-2[w];[0][w]vstack" -pix_fmt yuv420p "$2"
