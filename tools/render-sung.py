"""Original synthesized a cappella using local speech voice, pitched to historical PD scores.
Row Your Boat: E.O. Lyte in Franklin Square Song Collection 1881 p69.
Alphabet: simplified melody of traditional air in 1878 Breitkopf edition of Mozart K265.
No copyrighted audio, arrangement, or backing track.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, array, math, statistics, wave, os
temp=Path('/tmp/car-syllable-render');temp.mkdir(exist_ok=True)
RATE=22050
def freq(midi):return 440*2**((midi-69)/12)
def run(args):subprocess.run(args,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
def make_note(spec):
    word,midi,beat,duration=spec
    f=freq(midi); key=f'{word}-{midi}-{round(duration*1000)}'.replace(' ','_')
    out=temp/(key+'.raw')
    if out.exists() and out.stat().st_size>100:return out.read_bytes()
    ai=temp/(key+'.aiff');wav=temp/(key+'-input.raw');cut=temp/(key+'-trim.raw')
    pbase=max(37,min(60,round(45+math.log(f/177)/.043)))
    run(['say','-v','Karen','-r','115','-o',str(ai),f'[[pbas {pbase}]] [[pmod 0]] {word}'])
    run(['ffmpeg','-v','error','-i',str(ai),'-ac','1','-ar',str(RATE),'-f','s16le',str(wav),'-y'])
    y=array.array('h',wav.read_bytes()); 
    window=220
    peak=max(abs(v) for v in y) or 1;threshold=peak*.025
    active=[]
    for i in range(0,len(y),window):
        a=y[i:i+window]
        if a and math.sqrt(sum(v*v for v in a)/len(a))>threshold:active.append(i)
    if active:
        lo=max(0,active[0]-440);hi=min(len(y),active[-1]+660);y=y[lo:hi]
    cut.write_bytes(y.tobytes())
    tempo=len(y)/RATE/duration
    factors=[]
    while tempo<.5:factors.append(.5);tempo/=.5
    while tempo>2:factors.append(2);tempo/=2
    factors.append(tempo)
    filters=','.join(f'atempo={v:.5f}' for v in factors)+f',apad=pad_dur=0.15,atrim=duration={duration:.5f},afade=t=in:d=0.008,afade=t=out:st={max(.01,duration-.012):.5f}:d=0.012'
    run(['ffmpeg','-v','error','-f','s16le','-ar',str(RATE),'-ac','1','-i',str(cut),'-af',filters,'-f','s16le',str(out),'-y'])
    return out.read_bytes()

# Lyte 1881 score transposed D major to F major for a comfortable local synthetic vocal range.
# Durations in eighth-note units, tempo 0.235s per eighth.
row=[('roe',53,3),('roe',53,3),('roe',53,2),('your',55,1),('boat',57,3),
     ('jen',57,2),('lee',55,1),('down',57,2),('the',58,1),('stream',60,6),
     ('meh',65,1),('rih',65,1),('lee',65,1),('meh',60,1),('rih',60,1),('lee',60,1),
     ('meh',57,1),('rih',57,1),('lee',57,1),('meh',53,1),('rih',53,1),('lee',53,1),
     ('life',60,2),('is',58,1),('but',57,2),('uh',55,1),('dream',53,6)]
# Traditional Mozart theme simplified, with the familiar alphabet syllable subdivisions.
# G major (G3), quarter 0.43s. Whole letter names are sung in sequence, no modern added lyrics.
abc=[('ay',55,1),('bee',55,1),('see',62,1),('dee',62,1),('ee',64,1),('eff',64,1),('gee',62,2),
     ('aitch',60,1),('eye',60,1),('jay',59,1),('kay',59,1),('ell',57,.5),('em',57,.5),('en',57,.5),('oh',57,.5),('pee',55,2),
     ('cue',62,1),('are',62,1),('ess',60,2),('tee',59,1),('you',59,1),('vee',57,2),
     ('double you',62,2),('ex',60,1),('why',60,1),('and',59,1),('zed',57,3)]
def tune_note(raw,midi):
    # Pitch-synchronous overlap-and-add: hold the voiced part of each syllable
    # on the historical score note, preserving the recorded consonants.
    import numpy as np
    x=np.frombuffer(raw,dtype='<i2').astype(float)
    if len(x)<1000:return raw
    hop=160; win=740; half=win//2; centers=np.arange(half,len(x)-half,hop)
    periods=np.zeros(len(centers)); levels=np.zeros(len(centers))
    for i,c in enumerate(centers):
        y=x[c-half:c+half];y=y-y.mean();rms=np.sqrt(np.mean(y*y)); levels[i]=rms
        if rms<170:continue
        corr=np.correlate(y,y,'full')[len(y)-1:];corr=corr/(corr[0]+1e-8)
        candidates=[lag for lag in range(46,265) if corr[lag]>=corr[lag-1] and corr[lag]>=corr[lag+1] and corr[lag]>.53]
        if not candidates:continue
        peak=max(corr[lag] for lag in candidates)
        choices=[lag for lag in candidates if corr[lag]>=peak*.88]
        periods[i]=min(choices)
    # Fill brief gaps in sustained vowels only.
    for i in range(1,len(periods)-1):
        if not periods[i] and periods[i-1] and periods[i+1]:periods[i]=(periods[i-1]+periods[i+1])/2
    voiced=np.where(periods>0)[0]
    if not len(voiced):return raw
    regions=np.split(voiced,np.where(np.diff(voiced)>1)[0]+1)
    output=x.copy(); targetperiod=RATE/freq(midi)
    for region in regions:
        if len(region)<4:continue
        start=max(0,int(centers[region[0]]-hop));end=min(len(x),int(centers[region[-1]]+hop))
        if end-start<900:continue
        p=float(periods[region[0]]);first=max(start+int(p),int(centers[region[0]]));sl=max(start,int(first-p*.4));sr=min(end,int(first+p*.4)+1)
        center=sl+int(np.argmax(x[sl:sr]));marks=[]
        while center<end-int(p):
            near=int(np.argmin(np.abs(centers[region]-center)));p=float(periods[region[near]])
            if p<40:break
            marks.append((center,int(p)))
            expect=center+p;lo=int(max(center+p*.60,expect-.25*p));hi=int(min(end,expect+.25*p+1))
            if hi<=lo:break
            center=lo+int(np.argmax(x[lo:hi]))
        if len(marks)<3:continue
        output_region=np.zeros(end-start);weights=np.zeros(end-start);loc=np.array([m[0] for m in marks]);a=start+targetperiod
        while a<end-targetperiod:
            src,p=marks[int(np.argmin(abs(loc-a)))];width=min(p,src,len(x)-src-1)
            if width<20:break
            grain=x[src-width:src+width+1];window=np.hanning(len(grain));dest=int(round(a))-width-start
            l=max(0,dest);r=min(end-start,dest+len(grain));offset=l-dest
            if r>l:output_region[l:r]+=grain[offset:offset+r-l]*window[offset:offset+r-l];weights[l:r]+=window[offset:offset+r-l]
            a+=targetperiod
        valid=weights>.12
        reconstructed=output[start:end].copy();reconstructed[valid]=output_region[valid]/weights[valid]
        fade=min(320,(end-start)//3);alpha=np.ones(end-start);alpha[:fade]=np.linspace(0,1,fade);alpha[-fade:]=np.linspace(1,0,fade);alpha[~valid]=0
        output[start:end]=x[start:end]*(1-alpha)+reconstructed*alpha
    return np.clip(output,-28000,28000).astype('<i2').tobytes()

def render(name,score,unit):
    # Batch unique complete note renders, cache identical syllables.
    notes=[(word,midi,beat,beat*unit) for word,midi,beat in score]
    unique=list(dict.fromkeys(notes))
    with ThreadPoolExecutor(max_workers=3) as pool:
        data=dict(zip(unique,pool.map(make_note,unique)))
    data={n:tune_note(v,n[1]) for n,v in data.items()}
    pcm=b''.join(data[n] for n in notes)+b'\x00\x00'*int(RATE*.8)
    out=temp/(name+'.wav')
    with wave.open(str(out),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes(pcm)
    run(['ffmpeg','-v','error','-i',str(out),'-af','alimiter=limit=.8','-c:a','aac','-b:a','64k','-movflags','+faststart',name+'.m4a','-y'])
    print(name,len(pcm)/2/RATE,'seconds',len(notes),'pitched syllables')
render('row-sung',row,.235);render('alphabet-sung',abc,.43)
