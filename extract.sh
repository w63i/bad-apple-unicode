#!/bin/sh
set -e
V="$1"
ffmpeg -v error -i "$V" -map 0:v:0 -vf "crop=960:720:160:0,fps=30,scale=128:96:flags=area,format=gray" -f rawvideo - > frames128.raw
ffmpeg -v error -i "$V" -map 0:v:0 -vf "crop=960:720:160:0,fps=30,scale=320:240:flags=area,format=gray" -f rawvideo - > frames320.raw
python3 -c "
import numpy as np
np.save('frames128.npy', np.fromfile('frames128.raw', np.uint8).reshape(-1, 96, 128))
np.save('frames320.npy', np.fromfile('frames320.raw', np.uint8).reshape(-1, 240, 320))"
rm frames128.raw frames320.raw
ffmpeg -v error -y -i "$V" -map 0:a -c copy audio.m4a
echo "frames + audio ready"
