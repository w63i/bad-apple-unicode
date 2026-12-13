# this is what i used to create 'Bad Apple!! but __ unicode blah blah

## (i kinda scrapped the cmy one because i didnt really find it interesting enough to post and its just too blocky but if someone wants to revamp my cmy scrpt feel free)


## Requirements
- Python 3.10+, gcc, ffmpeg
- `pip install -r requirements.txt`
- Fonts at the paths in `glyphs.py`: DejaVu Sans, Noto Sans CJK Black (.ttc), FreeSerif, and TeX Gyre Heros (for labels and the letters version) Edit the `FONTS` list in `glyphs.py` if yours are in a different folder.
- about 6 GB of RAM and 3 GB of disk for temp files

## quick start (100-layer version)
```
chmod +x *.sh
./run_100_layers.sh "Bad Apple.mp4"
```
steps it runs: frame extraction, compiling `fit.c`, building the character library and indexes, fitting, rendering, and adding the audio.

## how it works
- **fit.c**: samples a character's mip pyramid (google if u dk what it is) under an linear map `glyph = C + W * R(theta) * flip * frame`
- scores the result against a frame using one of several compositing modes, a single layer, painting over a base, under an overlay, or CMY multiply.
- also refines placements with a pattern search that is subject to rules i made (crop stays inside the character, whole character on screen, crop must show an edge).
- **glyphs.py**: picks around 6,500 distinct characters from the fonts, extracts their outlines, and renders their respective 256 px bitmaps.
- **index.py**: builds mip pyramids, plus about 9 million 12×9 descriptors of rotated, scaled crops for nearest-neighbour candidate search with **faiss**
- **build_whole.py**: builds descriptors of whole characters placed in a 4:3 window, used by the 100-layer versio
- **common.py**: ctypes bindings and render helpers


`matchH.py` is the first attempt at the 100 layer one, which kept crops inside the character. i abandoned it because big characters couldn't fix small details. `prevcmy.py` makes quick low-res previews of CMY fits. all the rest should make sense

Notes:
- `match2` needs `solution.npy`, and `match3` needs `solution2.npy`.
- the "curvy characters only" CMY version needs `curve_ratio.npy`, the ratio of curve segments to all segments per character. Compute it from `lib.pkl` as follows: `sum(op=='C')/sum(op in 'CL')` over each character's `ops`.
- `renderN.py` expects `solN.npy` with 24 layers and adds one every 300 frames.

## Letters version
to do the alphabet one make a `letters/` working folder holding the core files: `fit.c`/`libfit.so`, `common.py`, `match.py`, `matchN.py`, `render2.py`, `renderN.py`, `glyphs.py`, plus `frames*.npy` and `audio.m4a`. Then run:
```
python3 alpha_lib.py # 52 letters in TeX Gyre Heros Bold
python3 index_a.py # dense crop index for them
NL=10 SEG=0 python3 matchN.py
python3 renderA.py solN.npy out.mp4
```

## Rules in the 100-layer version (`matchW.py`)
- 100 different characters per frame
- every character is fully on screen at any size
- a layer counts only if it fixes at least a quarter pixel on the 128×96 working copy (about 30 pixels at output size)
- layers 1–14 use a full search, layers 15–100 use a lighter search with a deeper fallback for optimizing purposes
- fully black or fully white frames place their layers offscreen (i know i know)
- checkpoints are saved after every layer so you can rerun to resume
