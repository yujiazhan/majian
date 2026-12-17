"""Render the recorded mixed steps. Requires Pillow and Arial or DejaVu fonts."""
import json
from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT/'examples/v3/pipeline-flash2.json').read_text())
runs = [data[mode][1] for mode in ('base','dynamic')]
assert runs[0]['tokens'] == runs[1]['tokens']
ends = [list(accumulate(r['ms']['mixed'])) for r in runs]
assert all(len(e)==16 for e in ends)
stop = max(e[-1] for e in ends)
W,H = 1120,604
bg,fg,sub = '#0b1524','#eff5ff','#a3b7ce'
colors = ('#b3abff','#56e6be')
mac = Path('/System/Library/Fonts/Supplemental')
@lru_cache(None)
def font(size,bold):
    path = mac/('Arial Bold.ttf' if bold else 'Arial.ttf')
    if not path.exists():
        path = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(path),size)

def frame(t):
    im=Image.new('RGB',(W,H),bg)
    draw=ImageDraw.Draw(im)
    def txt(x,y,s,z=19,c=fg,b=False,align='lm'):
        draw.text((x,y),str(s),fill=c,font=font(z,b),anchor=align)
    def box(x,y,w,h,c,r=6):
        draw.rounded_rectangle((x,y,x+w-1,y+h-1),radius=r,fill=c)
    for i in range(3):
        box(40+i*10,31+(2-i)*5,6,12+i*5,colors[1],2)
    txt(86,43,'MAJIAN   /   STEP REPLAY',17,colors[1],True)
    txt(1080,43,'Qwen3-4B     /     RTX 3090     /     FA2',18,sub,True,'rm')
    txt(40,98,'A long prompt joins two active streams',36,fg,True)
    txt(1079,99,'8x slow motion',19,sub,False,'rm')
    txt(41,145,'980 input tokens     +     2 decode tokens per step     /     64-token budget',21,sub)
    for j,e in enumerate(ends):
        c=colors[j]
        k=bisect_right(e,t)
        y=181+j*160
        box(36,y,1048,144,'#14243a',15)
        txt(60,y+32,('Eager mixed batch','Dynamic CUDA Graph + lookahead')[j],23,c,True)
        txt(777,y+32,f'{min(k*62,980):3d} / 980 prompt tokens',19,fg,False,'rm')
        for i in range(16):
            x=60+45*i
            box(x,y+59,40,23,'#2c415c')
            if i<k:
                box(x,y+59,40,23,c)
            if i==k:
                start = e[i-1] if i else 0
                span = int(40*(t-start)/(e[i]-start))
                if span>1: box(x,y+59,span,23,c,2)
        txt(60,y+112,f'Step {k:02d} / 16',18,sub,True)
        for z in range(2):
            x=245+z*279
            txt(x,y+112,'AB'[z],18,fg,True)
            for i in range(16):
                box(x+28+i*13,y+105,9,14,c if i<k else '#354962',3)
        draw.line((823,y+22,823,y+120),fill='#324761',width=1)
        txt(1053,y+59,'%.1f ms'%min(t,e[-1]),35,c,True,'rm')
        txt(1053,y+100,('FIRST TOKEN' if k==16 else 'PREFILL'),16,sub,True,'rm')
    txt(40,521,'Mixed phase',18,sub,True)
    box(202,517,876,8,'#273d57',3)
    if t>1:box(202,517,max(2,int(876*t/stop)),8,colors[1],3)
    txt(40,568,'A / B    Each tick is one generated token per stream.',18,sub)
    if t>=stop:
        txt(1078,567,f'{ends[0][-1]/ends[1][-1]:.2f}x   /   101 of 101 IDs match',21,colors[1],True,'rm')
    else:
        txt(1078,567,'RECORDED RUN    /    SEED 1',16,sub,True,'rm')
    return im

if __name__=='__main__':
    frames=[]
    palette = frame(stop).quantize(128)
    for t in list(range(0,int(stop),10))+[stop]:
        frames.append(frame(t).quantize(palette=palette,dither=Image.Dither.NONE))
    times=[80]*len(frames)
    times[0]+=600
    times[-1]=2400
    frames[0].save(ROOT/'examples/mixed-replay.gif',save_all=True,append_images=frames[1:],
                   duration=times,loop=0,disposal=1,optimize=True)
