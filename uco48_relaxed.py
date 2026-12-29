"""UCO48 FreeScan: raw, threshold-free descriptive electrical imaging."""
from __future__ import annotations
import argparse
import csv
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import json
import math
import queue
import struct
import threading
import time
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

N=48
HEADER=b"PH48"
PACKET=struct.Struct("<4sIIIB48H")
MASK=0xffffffff
FIELDS=["frame","epoch","seq","device_ms","phase_ms","light_command","host_s","missing_before"]+[f"ch{i:02}" for i in range(1,N+1)]

@dataclass(frozen=True)
class Frame:
    index:int
    epoch:int
    seq:int
    stamp:int
    phase:int
    light:int
    host:float
    missing:int
    raw:tuple
    def row(self):
        return [self.index,self.epoch,self.seq,self.stamp,self.phase,self.light,f"{self.host:.6f}",self.missing,*self.raw]


class Parser:
    """Retain every structurally valid PH48 packet, including flat/clipped values.
    Device reset/out-of-order counters are recorded as epochs, not filtered.
    There is no CRC in this existing protocol.
    """
    def __init__(self):
        self.buffer=bytearray()
        self.previous=None
        self.epoch=0
        self.accepted=0
        self.rejected=0
        self.gaps=0
        self.discarded_bytes=0
    def feed(self,chunk,host):
        self.buffer.extend(chunk)
        while True:
            i=self.buffer.find(HEADER)
            if i<0:
                if len(self.buffer)>3:
                    self.discarded_bytes+=len(self.buffer)-3
                    del self.buffer[:-3]
                return
            if i:
                self.discarded_bytes+=i
                del self.buffer[:i]
            if len(self.buffer)<PACKET.size:return
            _,seq,stamp,phase,light,*raw=PACKET.unpack_from(self.buffer)
            # Protocol validation only. 0, 1023, zero change and noise are valid.
            if light not in (0,1) or max(raw)>1023:
                self.rejected+=1
                self.discarded_bytes+=1
                del self.buffer[0]
                continue
            missing=0
            if self.previous is not None:
                ds=(seq-self.previous[0])&MASK
                dt=(stamp-self.previous[1])&MASK
                if ds==0 or ds>MASK//2 or dt>MASK//2:
                    self.epoch+=1
                else:
                    missing=ds-1
                    self.gaps+=missing
            self.previous=(seq,stamp)
            del self.buffer[:PACKET.size]
            self.accepted+=1
            yield Frame(self.accepted,self.epoch,seq,stamp,phase,light,host,missing,tuple(raw))


def json_save(path,values):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(values,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)

def open_port(requested):
    import serial
    from serial.tools import list_ports
    if requested: return serial.Serial(requested,115200,timeout=.1)
    ports=list(list_ports.comports())
    preferred=[p.device for p in ports if p.device.upper()=="COM6"]
    if preferred:chosen=preferred[0]
    elif len(ports)==1:chosen=ports[0].device
    else:
        known=", ".join(p.device for p in ports) or "none"
        raise RuntimeError(f"No unambiguous Arduino port. Detected: {known}. Use --port COM6 or the detected port.")
    print("Using serial port",chosen,flush=True)
    return serial.Serial(chosen,115200,timeout=.1)

def serial_send(ser,*commands):
    ser.write(("\n".join(commands)+"\n").encode("ascii"))
    ser.flush()

def read_record(row):
    return Frame(*[int(row[i]) for i in range(6)],float(row[6]),int(row[7]),tuple(map(int,row[8:])))

# ----- visual dashboard, no calibration or statistical gate -----
W,H=1120,760
BG="#101922";CARD="#192634";EDGE="#344755";WHITE="#e7eff7";MUTED="#a6b9c8"
TEAL="#55d6bd";ORANGE="#f5b367";BLUE="#6fa8ff";GOLD="#ffd180"

def get_font(size,bold=False):
    for f in ("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:return ImageFont.truetype(f,size)
        except OSError:pass
    return ImageFont.load_default()
F={(s,b):get_font(s,b) for s in (9,10,11,12,13,14,15,16,18,20,24,26) for b in (False,True)}
def txt(d,x,y,s,size=14,col=WHITE,bold=False,anchor=None):
    d.text((x,y),str(s),font=F[size,bold],fill=col,anchor=anchor)
def panel(d,box,title,sub):
    x,y,*_=box
    d.rounded_rectangle(box,8,fill=CARD,outline=EDGE)
    txt(d,x+10,y+8,title,16,WHITE,True);txt(d,x+10,y+29,sub,11,MUTED)
def signed_color(a,scale):
    z=np.clip(np.asarray(a,dtype=float)/max(float(scale),1e-12),-1,1)
    mid=np.array([35,48,61]);blue=np.array([68,154,244]);orange=np.array([251,147,58])
    rgb=mid+np.maximum(z,0)[...,None]*(orange-mid)+np.maximum(-z,0)[...,None]*(blue-mid)
    return np.clip(rgb,0,255).astype(np.uint8)
def grid(d,box,values,scale=None):
    x,y,x2,y2=box;cw=(x2-x)/6;ch=(y2-y)/8
    for j,v in enumerate(values):
        r,c=divmod(j,6)
        left,top=int(x+c*cw),int(y+r*ch)
        right,bot=int(x+(c+1)*cw)-2,int(y+(r+1)*ch)-2
        if not np.isfinite(v):
            rgb=(35,48,61);label="--"
        elif scale is None:
            g=int(v*255/1023);rgb=(g,g,g);label=str(int(v))
        else:
            rgb=tuple(signed_color(v,scale));label=f"{v:+.0f}"
        d.rectangle((left,top,right,bot),fill=rgb)
        lum=.299*rgb[0]+.587*rgb[1]+.114*rgb[2];fg="black" if lum>155 else "white"
        txt(d,left+2,top+1,f"{j+1:02d}",9,fg)
        txt(d,(left+right)//2,top+12,label,11,fg,False,"ma")
def exact_delta(frames):
    values=np.array([f.raw for f in frames],dtype=float)
    diff=np.full_like(values,np.nan)
    if len(frames)>1:
        diff[1:]=np.diff(values,axis=0)
        for j in range(1,len(frames)):
            if frames[j].epoch!=frames[j-1].epoch:
                diff[j]=np.nan
    return values,diff
def finite_max(a,default=1.):
    x=np.abs(a[np.isfinite(a)])
    return max(default,float(x.max())) if len(x) else default
def corr(values):
    if len(values)<2: return np.full((N,N),np.nan)
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.corrcoef(values,rowvar=False)
def safe_num(v,fmt=".2f"):
    return format(v,fmt) if v is not None and np.isfinite(v) else "n/a"

def make_dashboard(frames,source,mode,total_frames,gaps,rejected,final=False):
    last=frames[-1];raw,df=exact_delta(frames)
    delta=df[-1];scale=finite_max(df)
    im=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(im)
    txt(d,15,9,"UCO48  /  FREE SCAN",26,WHITE,True)
    txt(d,15,44,"3x3 copper oxide specimen  •  48 electrical channels  •  No mandatory calibration or controls",13,MUTED)
    txt(d,1105,12,"SIMULATED — NOT HARDWARE DATA" if source=="SIMULATED" else "HARDWARE ADC CAPTURE",16,GOLD if source=="SIMULATED" else TEAL,True,"ra")
    txt(d,1105,40,("SESSION REVIEW" if final else "CAPTURE REPLAY")+f"   |   {mode.upper()}   |   {last.host:.2f}s",13,WHITE,False,"ra")
    panel(d,(12,70,248,363),"RAW ADC","0–1023 grayscale | channel indices")
    grid(d,(23,114,238,350),raw[-1])
    panel(d,(259,70,495,363),"FRAME CHANGE","Last received minus previous received")
    grid(d,(270,114,485,350),delta,scale)
    txt(d,377,353,f"blue −{scale:.0f}   |   orange +{scale:.0f} ADC",9,MUTED,False,"ma")
    panel(d,(506,70,863,363),"48-CHANNEL TIME FIELD","Rows: CH01–CH48  |  raw ADC scale")
    x,y,x2,y2=542,120,852,339
    gray=(np.clip(raw.T/1023,0,1)*255).astype(np.uint8)
    im.paste(Image.fromarray(gray).convert("RGB").resize((x2-x,y2-y),Image.Resampling.NEAREST),(x,y))
    strip=np.array([[255,209,128] if f.light else [52,66,78] for f in frames],dtype=np.uint8).reshape(1,-1,3)
    im.paste(Image.fromarray(strip).resize((x2-x,7),Image.Resampling.NEAREST),(x,y-8))
    for i in (0,7,15,23,31,39,47):
        txt(d,x-5,y+int((i+.5)/48*(y2-y)),f"{i+1:02d}",10,MUTED,False,"rm")
    txt(d,x,342,f"{frames[0].host:.1f}s",10,MUTED);txt(d,x2,342,f"{last.host:.1f}s",10,MUTED,False,"ra")
    panel(d,(874,70,1108,363),"ACQUISITION","No rejection based on signal level")
    elapsed=last.host-frames[0].host
    fps=(len(frames)-1)/elapsed if elapsed>0 else None
    info=[("Frame",str(last.index)),("Device epoch",str(last.epoch)),("Device ms",str(last.stamp)),
          ("LED command","ON" if last.light else "OFF"),("Window rate",safe_num(fps,".1f")+" fps"),
          ("Raw mean",f"{raw[-1].mean():.2f}"),("Raw min/max",f"{raw[-1].min():.0f} / {raw[-1].max():.0f}"),
          ("ADC rails",f"{np.sum((raw[-1]==0)|(raw[-1]==1023))}/48"),
          ("Missing before",str(last.missing)),("RMS change",safe_num(np.sqrt(np.mean(delta**2))) if np.all(np.isfinite(delta)) else "n/a")]
    for i,(k,v) in enumerate(info):
        yy=116+i*22;txt(d,885,yy,k,12,MUTED);txt(d,1098,yy,v,12,WHITE,False,"ra")
    panel(d,(12,374,530,634),"ALL 48 TEMPORAL TRACES","Recent samples | shared raw ADC scale; no smoothing")
    x,y,x2,y2=53,424,517,606
    for v in (0,256,512,768,1023):
        yy=y2-v/1023*(y2-y)
        d.line((x,yy,x2,yy),fill=EDGE);txt(d,x-6,yy,str(v),10,MUTED,False,"rm")
    ts=np.array([f.host for f in frames]);span=max(ts[-1]-ts[0],1e-9)
    px=x+(ts-ts[0])/span*(x2-x)
    colors=[(80,190,220),(246,159,86),(150,196,112),(163,158,241),(231,125,178),(198,209,128)]
    for j in range(N):
        py=y2-raw[:,j]/1023*(y2-y)
        if len(frames)>1:d.line(list(zip(px.tolist(),py.tolist())),fill=colors[j%len(colors)],width=1)
        else:d.point((px[0],py[0]),fill=colors[j%len(colors)])
    txt(d,x,610,f"{ts[0]:.1f}s",10,MUTED);txt(d,x2,610,f"{ts[-1]:.1f}s",10,MUTED,False,"ra")
    panel(d,(541,374,863,634),"CHANNEL VARIABILITY","Peak-to-peak ADC counts, all channels")
    p2p=np.ptp(raw,axis=0);ys=max(1.,float(max(p2p)))
    x,y,x2,y2=580,425,850,606
    for frac in (0,.5,1):
        yy=y2-frac*(y2-y);d.line((x,yy,x2,yy),fill=EDGE);txt(d,x-5,yy,f"{frac*ys:.1f}",10,MUTED,False,"rm")
    bw=(x2-x)/N
    for j,v in enumerate(p2p):
        left=int(x+j*bw);right=max(left,int(x+(j+1)*bw)-1)
        d.rectangle((left,int(y2-v/ys*(y2-y)),right,y2),fill=TEAL)
    for j in (0,7,15,23,31,39,47):
        txt(d,x+(j+.5)*bw,y2+4,f"{j+1}",9,MUTED,False,"ma")
    panel(d,(874,374,1108,634),"48 × 48 CORRELATION","Blue −1 | orange +1 | gray undefined")
    cc=corr(raw);rgb=signed_color(np.nan_to_num(cc,nan=0),1)
    rgb[~np.isfinite(cc)]=[90,90,90]
    im.paste(Image.fromarray(rgb).resize((188,188),Image.Resampling.NEAREST),(898,422))
    txt(d,898,613,"CH01",10,MUTED);txt(d,1086,613,"CH48",10,MUTED,False,"ra")
    panel(d,(12,645,1108,748),"UNCONDITIONED MEASUREMENT","Descriptive statistics only; no carrier-detection threshold or pass/fail gate")
    txt(d,24,691,f"Window: {len(frames)} frames  |  captured: {total_frames:,}  |  sequence gaps: {gaps:,}  |  invalid packets: {rejected:,}",14,WHITE)
    txt(d,24,718,"Every valid ADC reading is retained. Electrical activity alone does not identify electron–hole pairs.",13,MUTED)
    return im

def render_gif(jobs,path,source,mode,count,gaps,rejected,ms,final=False):
    if not jobs:return
    images=[]
    for i,window in enumerate(jobs):
        image=make_dashboard(window,source,mode,count,gaps,rejected,final and i==len(jobs)-1)
        images.append(image.convert("P",palette=Image.Palette.ADAPTIVE,colors=128))
        if final and i==len(jobs)-1:image.save(path.with_name("UCO48_final.png"))
    temp=path.with_name(path.stem+".tmp.gif")
    delay=[ms]*len(images)
    if final:delay[-1]=max(ms,2200)
    images[0].save(temp,save_all=True,append_images=images[1:],duration=delay,loop=0,optimize=False,disposal=2)
    temp.replace(path)

def sample_jobs(frames,nframes,window):
    indices=np.unique(np.linspace(0,len(frames)-1,min(nframes,len(frames)),dtype=int))
    return [frames[max(0,j-window+1):j+1] for j in indices]

def full_session_jobs(path,count,frames,window):
    # One sequential CSV pass. Full data remain on disk and only bounded
    # windows around uniformly selected frame positions are retained.
    targets=set(np.unique(np.linspace(0,count-1,min(count,frames),dtype=int)).tolist())
    ring=deque(maxlen=window);jobs=[]
    with path.open(newline="") as f:
        r=csv.reader(f);header=next(r)
        if header!=FIELDS:raise ValueError("Unexpected CSV header")
        for i,row in enumerate(r):
            ring.append(read_record(row))
            if i in targets:jobs.append(list(ring))
    return jobs

class LiveRenderer:
    def __init__(self,root,a,source,mode):
        self.root=root;self.a=a;self.source=source;self.mode=mode
        self.q=queue.Queue(maxsize=1)
        self.error=None
        self.thread=threading.Thread(target=self._worker,daemon=True)
        self.thread.start()
    def submit(self,frames,count,gaps,rejected):
        item=(list(frames),count,gaps,rejected)
        try:self.q.put_nowait(item)
        except queue.Full:
            try:self.q.get_nowait()
            except queue.Empty:pass
            try:self.q.put_nowait(item)
            except queue.Full:pass
    def _worker(self):
        while True:
            item=self.q.get()
            if item is None:return
            try:
                frames,count,gaps,rejected=item
                jobs=sample_jobs(frames,min(self.a.gif_frames,28),self.a.window)
                render_gif(jobs,self.root/"UCO48_live.gif",self.source,self.mode,count,gaps,rejected,self.a.gif_ms)
            except Exception as e:
                self.error=str(e)
                print("Live GIF error:",e,flush=True)
    def close(self):
        # Pending rolling GIF is optional; final whole-session GIF is independent.
        while True:
            try:self.q.get_nowait()
            except queue.Empty:break
        self.q.put(None);self.thread.join()


def run_hardware(a,root,writer,parser,capture):
    ser=open_port(a.port)
    print("Reading",ser.port,flush=True)
    try:
        time.sleep(2)
        # No capability handshake or calibration. Explicitly leave the LED off,
        # unless --pulse was requested. START works with the existing PH48 firmware.
        serial_send(ser,"STOP")
        time.sleep(.15);ser.reset_input_buffer()
        if a.pulse:serial_send(ser,f"ON {a.on_ms}",f"OFF {a.off_ms}","PULSE")
        else:serial_send(ser,"LIGHT 0")
        serial_send(ser,"START","KEEP")
        start=last_keep=last_notice=time.monotonic()
        while not a.duration or time.monotonic()-start<a.duration:
            now=time.monotonic()
            if now-last_keep>.8:
                serial_send(ser,"KEEP");last_keep=now
            data=ser.read(min(8192,max(1,ser.in_waiting)))
            now=time.monotonic()
            for f in parser.feed(data,now-start):capture(f)
            if parser.accepted==0 and now-last_notice>5:
                print("Waiting for PH48 frames; check wiring/port/firmware. Ctrl+C stops.",flush=True)
                last_notice=now
    finally:
        try:serial_send(ser,"STOP")
        finally:ser.close()

def run_demo(a,parser,capture):
    rng=np.random.default_rng(48);rate=28
    duration=a.duration if a.duration else 14.
    base=rng.uniform(180,850,N);freq=rng.uniform(.10,.41,N);phase=rng.uniform(0,2*np.pi,N)
    for j in range(max(1,round(duration*rate))):
        t=j/rate
        wave=38*np.sin(2*np.pi*freq*t+phase)+17*np.sin(2*np.pi*.22*t)
        y=np.clip(np.rint(base+wave+rng.normal(0,5,N)),0,1023).astype(int)
        light=0
        if a.pulse:
            within=(t*1000)%(a.on_ms+a.off_ms);light=int(within>=a.off_ms)
        y=np.clip(y+light*8,0,1023)
        packet=PACKET.pack(HEADER,j,round(t*1000),round(t*1000),light,*y.tolist())
        for f in parser.feed(packet,t):capture(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",default=None,help="Auto-select COM6 or a single detected port")
    p.add_argument("--out",default=None);p.add_argument("--duration",type=float,default=0,help="0 = continuous until Ctrl+C (demo defaults to 14 simulated seconds)")
    p.add_argument("--demo",action="store_true");p.add_argument("--pulse",action="store_true",help="Optional illumination pulsing; default LED command off")
    p.add_argument("--on-ms",type=int,default=1500);p.add_argument("--off-ms",type=int,default=1500)
    p.add_argument("--refresh",type=float,default=15,help="Seconds between rolling GIF updates; 0 disables live GIF")
    p.add_argument("--window",type=int,default=240,help="Recent samples displayed per dashboard frame")
    p.add_argument("--gif-frames",type=int,default=60);p.add_argument("--gif-ms",type=int,default=120)
    a=p.parse_args()
    if not (math.isfinite(a.duration) and a.duration>=0 and math.isfinite(a.refresh) and a.refresh>=0 and 1<=a.on_ms<=600000 and 1<=a.off_ms<=600000 and 2<=a.window<=2000 and 1<=a.gif_frames<=200 and 20<=a.gif_ms<=5000):
        p.error("Invalid duration, timing or display parameters.")
    root=Path(a.out or ("UCO48_free_"+time.strftime("%Y%m%d_%H%M%S")))
    root.mkdir(parents=True,exist_ok=False)
    source="SIMULATED" if a.demo else "HARDWARE"
    mode="pulsed" if a.pulse else "passive"
    parser=Parser()
    ring=deque(maxlen=max(a.window*2,300))
    renderer=LiveRenderer(root,a,source,mode) if a.refresh and not a.demo else None
    meta=dict(source=source,mode=mode,protocol="PH48 / 113 bytes / 115200 baud / no CRC",
              started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),duration_requested_s=a.duration or None,
              calibration=False,signal_threshold=None,carrier_identity="not established",status="recording")
    json_save(root/"metadata.json",meta)
    start=last_render=last_print=time.monotonic();count=0;problem=None
    try:
        with (root/"frames.csv").open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(FIELDS)
            def capture(frame):
                nonlocal count,last_render,last_print
                writer.writerow(frame.row())
                ring.append(frame);count+=1
                now=time.monotonic()
                if now-last_print>=2:
                    print(f"{count:,} frames | {frame.host:.1f}s | ADC {min(frame.raw)}..{max(frame.raw)} | gaps {parser.gaps}",flush=True)
                    f.flush();last_print=now
                if renderer and now-last_render>=a.refresh:
                    renderer.submit(ring,count,parser.gaps,parser.rejected);last_render=now
            if a.demo:run_demo(a,parser,capture)
            else:run_hardware(a,root,writer,parser,capture)
    except KeyboardInterrupt:
        meta["status"]="stopped_by_user"
        print("\nStopped; generating whole-session GIF.",flush=True)
    except Exception as e:
        problem=e;meta["status"]="partial_error";meta["error"]=str(e)
        print("Capture error:",e,flush=True)
    else:meta["status"]="completed"
    finally:
        if renderer:renderer.close()
        meta.update(valid_frames=count,sequence_gaps=parser.gaps,invalid_packet_candidates=parser.rejected,bytes_discarded=parser.discarded_bytes,
                    counter_epochs=parser.epoch+1 if count else 0,live_render_error=renderer.error if renderer else None)
        json_save(root/"metadata.json",meta)
    if count:
        print("Rendering full-session GIF from retained raw CSV...",flush=True)
        jobs=full_session_jobs(root/"frames.csv",count,a.gif_frames,a.window)
        render_gif(jobs,root/"UCO48_complete.gif",source,mode,count,parser.gaps,parser.rejected,a.gif_ms,final=True)
        print("Saved",root/"UCO48_complete.gif",flush=True)
    else:
        print("No valid measured frames; no GIF fabricated.",flush=True)
    if problem:raise SystemExit(1)

if __name__=="__main__":main()
