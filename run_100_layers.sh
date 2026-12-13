#!/bin/sh
set -e
./extract.sh "$1"
gcc -O3 -march=native -ffast-math -shared -fPIC fit.c -o libfit.so -lm
python3 glyphs.py
python3 index.py
python3 -c "import numpy as np
B=np.load('bms.npy'); out=np.zeros((len(B),4),np.float32)
for i,b in enumerate(B):
    ys,xs=np.where(b>8); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    out[i]=[(x0+x1)/2,(y0+y1)/2,(x1-x0)/2+0.5,(y1-y0)/2+0.5]
np.save('bbox.npy',out)"
python3 build_whole.py
python3 matchW.py
python3 renderH.py solW.npy W1.mp4 0 3541 &
python3 renderH.py solW.npy W2.mp4 3541 7082 &
wait
printf "file 'W1.mp4'\nfile 'W2.mp4'\n" > wlist.txt
ffmpeg -v error -y -f concat -safe 0 -i wlist.txt -c copy W_noaudio.mp4
ffmpeg -v error -y -i W_noaudio.mp4 -i audio.m4a -map 0:v -map 1:a -c copy -shortest "Bad Apple but its 100 layers of Unicode.mp4"
echo done
