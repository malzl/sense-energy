#!/usr/bin/env bash
# contact.sh first last out.png: a contact sheet of pages of the layout build
S=/tmp/claude-1018/s/717772030210/scratchpad/audit; mkdir -p $S/contact; rm -f $S/contact/p_*.png
gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r${RES:-45} -dFirstPage=$1 -dLastPage=$2 -sOutputFile=$S/contact/p_%02d.png ${PDF:-$S/layout4/main.pdf}
/home/malzn/sense-energy/.venv/bin/python -B - $S/contact $3 ${COLS:-6} <<'P'
import sys,glob
from PIL import Image
im=[Image.open(f) for f in sorted(glob.glob(sys.argv[1]+"/p_*.png"))]; c=int(sys.argv[3]); w,h=im[0].size; r=-(-len(im)//c)
o=Image.new("RGB",(w*c,h*r),"white")
for k,i in enumerate(im): o.paste(i,(w*(k%c),h*(k//c)))
o.save(sys.argv[2]); print(o.size)
P
