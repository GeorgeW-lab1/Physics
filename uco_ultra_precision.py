#!/usr/bin/env python3
"""UCO / UFTI optical precision analyzer — George Wagenknecht project.
Measures camera intensity changes, not thoughts or neural activity.
Install: py -3.12 -m pip install numpy opencv-python
Run:     py -3.12 uco_ultra_precision.py
Test:    py -3.12 uco_ultra_precision.py --self-test
Only consenting subjects and controlled optical targets should be recorded.
No image recording by default; CSV contains aggregate optical measurements.
"""
import argparse
import csv
import math
import sys
import time
from collections import deque
from pathlib import Path
import numpy as np

EPS = 1e-12

def gray64(frame):
    """Keep input digital counts; no intermediate 8-bit grayscale rounding."""
    if frame.ndim == 2:
        return frame.astype(np.float64)
    b, g, r = (frame[..., i].astype(np.float64) for i in range(3))
    return .114*b + .587*g + .299*r

class Reference:
    """Per-pixel sample variance via online Welford updates."""
    def __init__(self):
        self.n = 0
        self.mean = self.m2 = None
    def add(self, x):
        if not self.n:
            self.mean = x.copy()
            self.m2 = np.zeros_like(x)
        self.n += 1
        d = x-self.mean
        self.mean += d/self.n
        self.m2 += d*(x-self.mean)
    def variance(self):
        return self.m2/max(self.n-1, 1)

class PixelField:
    """Causal per-pixel optical filter; time is host arrival, not sensor time.

    State x is exposure-averaged intensity, not a recovered instantaneous
    photon waveform. Noise weights are empirical, not calibrated confidence
    intervals. No cross-pixel mixing except optional common-mode subtraction.
    """
    def __init__(self, tau=.12, noise_floor=.5, block=60, max_gap=.2):
        self.tau, self.floor, self.block, self.max_gap = tau, noise_floor, block, max_gap
        self.reference = None
        self.reset()
    def reset(self):
        self.t = self.x = self.raw = self.v = self.acc = self.noise = self.p = None
        self.previous_delta = None
        self.sq = np.zeros(3)
        self.count = self.tests = 0
        self.alive = np.ones(3, dtype=bool)
        self.selected = 0
        self.last_rmse = np.full(3, np.nan)
    def set_reference(self, ref):
        self.reference = ref
        self.reset()
    def update(self, y, t, full_scale=255.):
        if self.x is not None and self.x.shape != y.shape:
            self.reference = None
            self.reset()
        valid = self.t is not None and 0 < t-self.t <= self.max_gap
        saturated = (y <= 0) | (y >= full_scale)
        if not valid:
            self.x = y.copy()
            self.raw = y.copy()
            self.v = np.zeros_like(y)
            self.acc = np.zeros_like(y)
            self.noise = np.full_like(y, self.floor**2)
            self.p = self.noise.copy()
            self.previous_delta = None
            self.sq.fill(0)
            self.count = 0
            dt = 0.
            delta = np.zeros_like(y)
        else:
            dt = t-self.t
            alpha = -np.expm1(-dt/self.tau)
            beta = -np.expm1(-dt/(8*self.tau))
            # Forecasts made before observing the current sample.
            forecasts = (self.raw, self.x, np.clip(self.x+self.v*dt,0,full_scale))
            usable = (~saturated) & (self.raw > 0) & (self.raw < full_scale)
            if np.any(usable):
                for i, pred in enumerate(forecasts):
                    self.sq[i] += np.mean((pred[usable]-y[usable])**2)
                self.count += 1
            prior = forecasts[self.selected]
            # Reference variance is measured under matched illumination.
            # Without a reference, temporal differences include real signal.
            raw_delta = y-self.raw
            if self.reference is None:
                # Use second differences to reduce contamination by linear trends.
                if self.previous_delta is not None:
                    estimate = (raw_delta-self.previous_delta)**2/6.
                    self.noise += beta*(estimate-self.noise)
                noise = np.maximum(self.noise, self.floor**2)
            else:
                noise = np.maximum(self.reference.variance(), self.floor**2)
            self.previous_delta = raw_delta
            # Scalar adaptive Kalman-like intensity update, pixel by pixel.
            # The process term sets responsiveness; strong changes increase gain.
            innovation = y-prior
            process = noise*alpha**2 + alpha*np.maximum(innovation**2-noise,0.)
            pred_var = self.p+process
            gain = pred_var/(pred_var+noise)
            gain = np.clip(gain, alpha*.25, 1.)
            updated = prior+gain*innovation
            updated = np.where(saturated,y,updated)
            correction = updated-self.x
            old_v = self.v
            self.v = old_v+alpha*(correction/dt-old_v)
            self.acc += alpha*((self.v-old_v)/dt-self.acc)
            self.p = (1-gain)**2*pred_var+gain**2*noise
            delta = correction
            self.x = updated
            self.raw = y.copy()
            # Nested UFTI acceptance sets; selection applies NEXT observation.
            if self.count >= self.block:
                self.last_rmse = np.sqrt(self.sq/self.count)
                limit = self.last_rmse[0]*1.15+self.floor
                self.alive &= self.last_rmse <= limit
                survivors = np.flatnonzero(self.alive)
                self.selected = int(survivors[np.argmin(self.last_rmse[survivors])]) if len(survivors) else 0
                self.tests += 1
                self.sq.fill(0)
                self.count = 0
        self.t = t
        # Spatial common mode / orthogonal contrast field on unsaturated pixels.
        mask = ~saturated
        common = float(delta[mask].mean()) if mask.any() else np.nan
        residual = np.where(mask, delta-common, np.nan)
        noise = np.sqrt(np.maximum(self.reference.variance() if self.reference is not None else self.noise, self.floor**2))
        # Normalize changes using reference temporal variation (not thought probability).
        score = np.where(mask, residual/(np.sqrt(2)*noise), np.nan)
        energy = np.sum(delta[mask]**2)
        eta = float(mask.sum()*common**2/energy) if energy > EPS else np.nan
        return dict(raw=y, intensity=self.x, velocity=self.v, acceleration=self.acc,
                    residual=residual, noise=noise, score=score, eta=eta,
                    common=common, gap=not valid, dt=dt, saturated=saturated)

def rms(x):
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x*x))) if x.size else float('nan')

def self_test():
    shape = (32,48)
    ref = Reference()
    rng = np.random.default_rng(19)
    for _ in range(400):
        ref.add(100+rng.normal(0,1.5,shape))
    assert abs(ref.variance().mean()-2.25)<.1
    f=PixelField(block=20)
    f.set_reference(ref)
    rawerr=[]; filtered=[]
    for k in range(160):
        target=np.full(shape,100.)
        y=target+rng.normal(0,1.5,shape)
        result=f.update(y,k/30)
        if k>20:
            rawerr.append(np.mean((y-target)**2))
            filtered.append(np.mean((result['intensity']-target)**2))
    assert np.mean(filtered)<np.mean(rawerr)
    assert f.tests>0 and f.alive[0]
    # Full resolution: a single changed pixel remains distinct from neighbors.
    f.reset()
    base=np.full(shape,100.)
    f.update(base,0)
    changed=base.copy(); changed[10,12]+=40
    d=f.update(changed,.033)
    assert np.unravel_index(np.nanargmax(d['score']),shape)==(10,12)
    assert d['intensity'][10,12]>d['intensity'][10,13]+10
    assert abs(np.nansum(d['residual']))<1e-9
    assert 0<=d['eta']<=1
    d=f.update(base,2)
    assert d['gap'] and not np.any(d['velocity'])
    assert np.allclose(d['intensity'],base)
    clipped=base.copy(); clipped[0,0]=255
    d=f.update(clipped,2.033)
    assert np.isnan(d['score'][0,0])
    gray=gray64(np.array([[[0,1,0]]],dtype=np.uint8))
    assert abs(gray[0,0]-.587)<EPS
    print(f'PASS: stationary synthetic raw RMSE {np.sqrt(np.mean(rawerr)):.4f} ADU; filtered RMSE {np.sqrt(np.mean(filtered)):.4f} ADU')
    print('PASS: pixel localization, reference variance, gap reset, clipping mask, float64 conversion, forecast comparison, common-mode projection.')

def render_map(cv2, x, scale, signed=False, cmap=None):
    z = x/scale
    z = (.5+.5*z) if signed else z
    u=(np.clip(np.nan_to_num(z,nan=0.),0,1)*255).astype(np.uint8)
    display=cv2.applyColorMap(u,cmap if cmap is not None else cv2.COLORMAP_TURBO)
    display[~np.isfinite(x)]=(0,0,0)
    return display

def dashboard(cv2, data, f, status, full_scale, matched, fps, shape, ref_progress, scale):
    panels=[]
    specs=[('RAW | ADU',data['raw'],full_scale,False),
           ('FILTERED | ADU',data['intensity'],full_scale,False),
           ('LOCAL CONTRAST | ADU',data['residual'],scale,True),
           ('VELOCITY | ADU/s',data['velocity'],scale*30,True),
           ('ACCELERATION | ADU/s^2',data['acceleration'],scale*900,True),
           ('NOISE | ADU',data['noise'],scale,False),
           ('NORMALIZED CONTRAST | +/- 6',data['score'],6,True)]
    for title, values, lim, signed in specs:
        if title.startswith(('RAW','FILTERED')):
            im=(np.clip(values/full_scale,0,1)*255).astype(np.uint8)
            im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
        else:
            im=render_map(cv2,values,lim,signed)
        im=cv2.resize(im,(350,220),interpolation=cv2.INTER_NEAREST)
        p=np.zeros((250,350,3),np.uint8); p[30:]=im
        cv2.putText(p,title,(7,21),0,.48,(230,230,230),1,cv2.LINE_AA)
        panels.append(p)
    p=np.full((250,350,3),25,np.uint8)
    messages=[f'{shape[1]} x {shape[0]} native pixels',f'Host cadence: {fps:.1f} FPS',
              f'Common mode: {data["common"]:+.3f} ADU',f'Local RMS: {rms(data["residual"]):.3f} ADU',
              f'Noise RMS: {rms(data["noise"]):.3f} ADU',f'Clipped: {data["saturated"].mean():.2%}',
              f'Forecast survivors: {f.alive.sum()}/3',
              'Noise: matched reference' if matched else 'Noise: provisional estimate',
              f'Ref samples: {ref_progress}',status]
    for i,s in enumerate(messages):
        cv2.putText(p,s,(8,19+i*22),0,.46,(190,235,215),1,cv2.LINE_AA)
    panels.append(p)
    canvas=np.vstack([np.hstack(panels[:4]),np.hstack(panels[4:])])
    footer=np.full((55,1400,3),24,np.uint8)
    cv2.putText(footer,'UCO / UFTI | optical measurement only | host timestamps | no thought inference',(10,20),0,.55,(220,220,220),1,cv2.LINE_AA)
    cv2.putText(footer,'R: matched stationary reference   N: reset   Q/Esc: quit   +/-: contrast display scale',(10,43),0,.52,(220,220,220),1,cv2.LINE_AA)
    return np.vstack([canvas,footer])


class SignalSphere:
    """Intensity-radius and channel-contrast direction; not physical XYZ."""
    basis = np.array([[1,-1,0,0], [1,1,-2,0], [1,1,1,-3]], float)
    basis /= np.linalg.norm(basis, axis=1)[:,None]
    def __init__(self, stability=.18, center=(0.,0.,0.), radius=1.):
        self.stability = stability
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        if self.center.shape != (3,) or not np.all(np.isfinite(self.center)) or not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Invalid sphere geometry")

        self.points = deque(maxlen=600)

    def world_points(self, local):
        return self.center + self.radius * np.asarray(local, dtype=float)

    def move(self, delta):
        new = self.center + np.asarray(delta, dtype=float)
        if new.shape != (3,) or not np.all(np.isfinite(new)):
            raise ValueError("Invalid sphere translation")
        self.center = new
    def reset(self):
        self.points.clear()
    def update(self, values):
        v = np.asarray(values, float)
        if np.all(np.isfinite(v)):
            radius = float(np.clip(v.mean() / 255., 0., 1.))
            contrast = self.basis @ v
            magnitude = np.linalg.norm(contrast)
            direction = contrast / magnitude if magnitude > 1e-9 else np.array([0., 0., 1.])
            self.points.append(direction * radius)
    def phase_points(self, recent):
        # Use only the contiguous measured segment, never bridge gaps.
        rr=list(recent)
        for j in range(len(rr)-1,-1,-1):
            if rr[j][3] or (j and rr[j][0]<=rr[j-1][0]):
                rr=rr[j:]; break
        if len(rr)<3: return np.empty((0,3))
        t=np.array([r[0] for r in rr]); y=np.array([r[2] for r in rr])
        if not np.all(np.isfinite(y)): return np.empty((0,3))
        dt=np.diff(t)
        if np.any(dt<=0): return np.empty((0,3))
        # Causal low-pass filters before and after differentiation.
        tau=self.stability
        smooth=y[0]; baseline=y[0]; velocity=acceleration=0.
        scale=np.array([.01,.01/tau,.01/tau**2])
        pose=np.zeros(3); result=[]
        for k,h in enumerate(dt,1):
            alpha=-np.expm1(-h/tau)
            old=smooth; smooth+=alpha*(y[k]-smooth)
            old_v=velocity; velocity+=alpha*((smooth-old)/h-velocity)
            acceleration+=alpha*((velocity-old_v)/h-acceleration)
            baseline+=-np.expm1(-h/(8*tau))*(smooth-baseline)
            f=np.array([smooth-baseline,velocity,acceleration])
            floor=np.array([.01,.01/tau,.01/tau**2])
            # Slow gain adaptation prevents sudden rescaling of the trajectory.
            scale+=-np.expm1(-h/(12*tau))*(np.maximum(2*np.abs(f),floor)-scale)
            target=np.tanh(f/np.maximum(scale,floor))
            target=.85*target/max(1.,np.linalg.norm(target))
            pose+=alpha*(target-pose)
            if k>=2: result.append(pose.copy())
        return np.asarray(result).reshape(-1,3)
    def render(self, cv2, recent=None):
        image = np.full((560, 650, 3), 24, np.uint8)
        center = np.array([325,270]); radius = 210
        angle = .55
        rot = np.array([[np.cos(angle),0,np.sin(angle)], [0,1,0], [-np.sin(angle),0,np.cos(angle)]])
        b=.42
        rot=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]]) @ rot
        def xy(p):
            q = np.asarray(p) @ rot.T
            return tuple(map(int, np.rint(center + radius*q[:2]*[1,-1])))
        cv2.circle(image, tuple(map(int, center)), radius, (100,100,100), 1)
        t = np.linspace(0,2*np.pi,100)
        for axis in range(3):
            ring = np.zeros((len(t),3)); ring[:,(axis+1)%3]=np.cos(t); ring[:,(axis+2)%3]=np.sin(t)
            cv2.polylines(image,[np.array([xy(p) for p in ring],np.int32)],True,(65,80,90),1)
        for axis in range(3):
            v=np.eye(3)[axis]; cv2.line(image,xy(-v),xy(v),(100,110,120),1)
            cv2.putText(image,('X','Y','Z')[axis],xy(v*.92),0,.5,(200,200,200),1)
        points=self.phase_points(recent) if recent is not None and len(recent) else np.empty((0,3))
        if len(points):
            cv2.putText(image,f'X {points[-1,0]:+.6f}  Y {points[-1,1]:+.6f}  Z {points[-1,2]:+.6f}',(18,76),0,.55,(200,230,200),1)
        else:
            cv2.putText(image,'Waiting for 3 contiguous samples',(18,76),0,.55,(200,230,200),1)
        if len(points):
            # Display only measured samples; do not bridge acquisition gaps.
            for i,p in enumerate(points):
                strength=int(70+185*(i+1)/len(points))
                cv2.circle(image,xy(p),2,(80,strength,100),-1)
            cv2.line(image,xy(np.zeros(3)),xy(points[-1]),(100,180,200),1)
            cv2.circle(image,xy(points[-1]),5,(100,255,255),-1)
            corners=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*.075+points[-1]
            for i in range(8):
                for j in range(i+1,8):
                    if (i^j) in (1,2,4):
                        cv2.line(image,xy(corners[i]),xy(corners[j]),(100,255,255),2,cv2.LINE_AA)
            cv2.putText(image,f'Phase-space radius: {np.linalg.norm(points[-1]):.6f}',(18,52),0,.55,(100,255,255),1)
        cv2.putText(image,'LIVE OPTICAL PHASE SPACE',(18,28),0,.7,(230,230,230),1)
        cv2.putText(image,'X: intensity | Y: velocity | Z: acceleration',(18,510),0,.52,(200,200,200),1)
        cv2.putText(image,'Centre (hypothetical): '+', '.join(f'{v:.4g}' for v in self.center),(18,100),0,.48,(200,200,200),1)
        if len(points):
            cv2.putText(image,'Global: '+', '.join(f'{v:.4g}' for v in self.world_points(points[-1])),(18,122),0,.48,(200,200,200),1)
        cv2.putText(image,'Move: A/D X, S/W Y, Z/X Z | H home',(18,535),0,.52,(200,200,200),1)
        return image



class PrecisionChart:
    """Bounded scalar history; each entry corresponds to a real camera frame.
    Plot coordinates are computed in float64 with 8-bit subpixel display
    coordinates. Display magnification does not increase camera resolution.
    """
    def __init__(self, seconds=20., capacity=100000):
        self.seconds = seconds
        self.samples = deque(maxlen=capacity)
    def append(self, row):
        self.samples.append(tuple(row))
    def clear(self):
        self.samples.clear()
    def visible(self):
        if not self.samples:
            return np.empty((0, 13), dtype=np.float64)
        cutoff = self.samples[-1][0] - self.seconds
        selected = []
        for sample in reversed(self.samples):
            if sample[0] < cutoff:
                break
            selected.append(sample)
        return np.array(selected[::-1], dtype=np.float64)
    @staticmethod
    def range_for(values):
        finite = values[np.isfinite(values)]
        if not finite.size:
            return 0., -1., 1.
        offset = float(np.median(finite))
        centered = finite-offset
        lo, hi = float(centered.min()), float(centered.max())
        # Do not magnify floating rounding below numerical precision.
        pad=max(.07*(hi-lo), 64*np.spacing(max(abs(offset),1.)), 1e-12)
        return offset, lo-pad, hi+pad
    @staticmethod
    def segments(t, y, gaps):
        """Indices for contiguous measured observations, never span gaps."""
        result=[]; begin=None
        for i in range(len(t)):
            valid=np.isfinite(t[i]) and np.isfinite(y[i])
            brk=i>0 and (gaps[i] or t[i]<=t[i-1])
            if begin is not None and (brk or not valid):
                result.append(slice(begin,i)); begin=None
            if valid and begin is None:
                begin=i
        if begin is not None:
            result.append(slice(begin,len(t)))
        return result
    def render(self, cv2):
        width,height=1440,900
        canvas=np.full((height,width,3),19,np.uint8)
        def text(s,x,y,color=(198,209,222),size=.5):
            cv2.putText(canvas,str(s),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
        text('UCO / UFTI | PRECISION OPTICAL CHART',20,29,(230,240,250),.80)
        a=self.visible()
        if not len(a):
            text('Waiting for measured samples',20,60)
            return canvas
        last=a[-1,0]; t=a[:,0]-last
        gaps=a[:,-1].astype(bool)
        text(f'Host elapsed {last:.6f} s   |   {len(a):,} measured frames   |   Window {self.seconds:g} s   |   No gap interpolation',20,59)
        colors=((70,182,255),(111,235,156),(233,184,103),(223,128,210))
        def plot(x,y,w,h,title,series,labels,cols):
            text(title,x,y+17,(232,239,245),.56)
            offset,lo,hi=self.range_for(a[:,series])
            # Explicit offset lets tiny fluctuations use the full display range.
            text(f'Axis baseline {offset:.12g}; ticks show deviation',x,y+38,(150,165,182),.40)
            left=x+112; right=x+w-16; top=y+64; bottom=y+h-39
            for j in range(5):
                v=hi-(hi-lo)*j/4
                yy=int(round(top+(bottom-top)*j/4))
                cv2.line(canvas,(left,yy),(right,yy),(48,58,71),1,cv2.LINE_AA)
                text(f'{v:+.5g}',x+2,yy+4,(167,182,197),.40)
            for j in range(5):
                xx=int(round(left+(right-left)*j/4))
                cv2.line(canvas,(xx,top),(xx,bottom),(48,58,71),1,cv2.LINE_AA)
                dx=-self.seconds*(1-j/4)
                text(f'{dx:.3g}s',min(xx-12,right-27),bottom+19,(167,182,197),.40)
            # Fixed-point subpixel coordinates for the renderer; no resampling.
            for k,idx in enumerate(series):
                values=a[:,idx]
                col=cols[k]
                if len(series)==1:
                    label_x=x+3
                else:
                    label_x=x+3+k*(w//len(series))
                v=values[-1]
                text(f'{labels[k]} {v:.10g}' if np.isfinite(v) else f'{labels[k]} --',label_x,y+56,col,.43)
                for segment in self.segments(t,values,gaps):
                    xx=left+(t[segment]+self.seconds)*(right-left)/self.seconds
                    yy=bottom-(values[segment]-offset-lo)*(bottom-top)/(hi-lo)
                    xy=np.rint(np.column_stack((xx,yy))*256).astype(np.int32)
                    if len(xy)>1:
                        cv2.polylines(canvas,[xy],False,col,1,cv2.LINE_AA,8)
                    if len(a)<=180 or len(xy)==1:
                        for pt in xy:
                            cv2.circle(canvas,tuple(map(int,pt)),256,col,-1,cv2.LINE_AA,8)
            cv2.rectangle(canvas,(left,top),(right,bottom),(75,91,109),1)
        plot(18,74,1404,300,'Measured intensity / filtered intensity (ADU)',[1,2],['Raw','Filtered'],colors[:2])
        plot(18,382,700,243,'Velocity (ADU/s)',[3],['Signed mean'],[colors[2]])
        plot(724,382,698,243,'Acceleration (ADU/s²)'.replace('²','^2'),[4],['Signed mean'],[colors[3]])
        plot(18,627,465,230,'Spatial contrast (ADU RMS)',[5],['Contrast'],[colors[0]])
        plot(489,627,465,230,'Pixel noise (ADU RMS)',[6],['Noise'],[colors[1]])
        plot(960,627,462,230,'Common-mode fraction (0–1)'.replace('–','-'),[7],['Fraction'],[colors[2]])
        text('[/] change time window | C clear chart history | R matched noise reference | Optical measurements only',20,877,(170,183,198),.51)
        return canvas

def chart_self_test():
    chart=PrecisionChart(seconds=2.)
    for t,value,gap in [(0.,100.,True),(.01,100.00000001,False),(.7,100.00000002,True),(2.,100.00000003,False),(3.,100.00000004,True)]:
        chart.append([t,value,value,1.,2.,3.,4.,.5,0.,0.,0.,0.,gap])
    arr=chart.visible()
    assert np.allclose(arr[:,0],[2.,3.])
    base,lo,hi=chart.range_for(arr[:,1:3])
    assert 0<hi-lo<1e-6
    slices=chart.segments(np.arange(5.),np.array([1.,2.,3.,np.nan,5.]),[True,False,True,False,False])
    assert [(s.start,s.stop) for s in slices]==[(0,2),(2,3),(4,5)]
    # A constant value gives a finite nonzero plotting range.
    assert chart.range_for(np.full(5,100.))[2]>chart.range_for(np.full(5,100.))[1]
    print('PASS: precise chart time window, narrow numeric range, gap segmentation, constant signal.')


def run(args):
    import cv2
    cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW if sys.platform=='win32' else cv2.CAP_ANY)
    if not cap.isOpened():
        cap.release()
        cap=cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise SystemExit('Cannot open camera. Try --camera 1.')
    for prop,value in [(cv2.CAP_PROP_FRAME_WIDTH,args.width),(cv2.CAP_PROP_FRAME_HEIGHT,args.height),
                       (cv2.CAP_PROP_FPS,args.fps),(cv2.CAP_PROP_AUTO_EXPOSURE,.25),
                       (cv2.CAP_PROP_AUTOFOCUS,0),(cv2.CAP_PROP_AUTO_WB,0)]:
        cap.set(prop,value)
    if args.camera_exposure is not None:
        cap.set(cv2.CAP_PROP_EXPOSURE,args.camera_exposure)
    print('Camera settings are requests; driver may ignore them. Verify gain/exposure/focus manually.')
    print('Hold illumination, geometry and settings constant during reference capture.')
    f=PixelField(args.tau,args.noise_floor,args.block,args.max_gap)
    reference=None
    start=time.monotonic()
    last=0.
    frame_count=0
    scale=args.display_scale
    recent=deque(maxlen=300)
    chart=PrecisionChart(args.chart_seconds)
    chart_last=-np.inf
    chart_dirty=True
    sphere=SignalSphere(args.tau)
    capture_ref=args.reference_frames if args.auto_reference else 0
    if not args.headless:
        for window, width, height in [('UCO ultra precision',1200,475),('Optical phase space',650,560),('UCO / UFTI precision optical chart',1200,750)]:
            cv2.namedWindow(window,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window,width,height)
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf-8') as file:
        csvout=csv.writer(file)
        csvout.writerow(['host_seconds','frame','width','height','dt_seconds','raw_mean_adu','filtered_mean_adu','contrast_rms_adu','noise_rms_adu','velocity_rms_adu_per_s','acceleration_rms_adu_per_s2','common_adu','common_fraction','clipped_fraction','reference_samples','forecast_tests','forecast_survivors','gap','velocity_mean_adu_per_s','acceleration_mean_adu_per_s2'])
        try:
            while True:
                ok,frame=cap.read()
                t=time.monotonic()
                if not ok: raise RuntimeError('Camera read failed')
                frame_count+=1
                full_scale=float(args.full_scale or (np.iinfo(frame.dtype).max if np.issubdtype(frame.dtype,np.integer) else 1.))
                y=gray64(frame)
                if capture_ref:
                    if reference is None or (reference.mean is not None and reference.mean.shape!=y.shape):
                        reference=Reference()
                    reference.add(y)
                    capture_ref-=1
                    if not capture_ref:
                        f.set_reference(reference)
                        recent.clear()
                        chart.clear()
                        print(f'Matched reference captured: {reference.n} frames.')
                d=f.update(y,t,full_scale)
                if d['gap']: recent.clear()
                recent.append((t-start,float(y.mean()),float(d['intensity'].mean()),d['gap']))
                fps=1/d['dt'] if d['dt'] else 0.
                refn=f.reference.n if f.reference is not None else 0
                status='Collecting reference' if capture_ref else ('Host gap / restart' if d['gap'] else 'Optical acquisition')
                raw_mean=float(y.mean())
                filtered_mean=float(d['intensity'].mean())
                contrast_rms=rms(d['residual'])
                noise_rms=rms(d['noise'])
                velocity_mean=float(d['velocity'].mean()) if not d['gap'] else np.nan
                acceleration_mean=float(d['acceleration'].mean()) if not d['gap'] else np.nan
                chart.append([t-start,raw_mean,filtered_mean,velocity_mean,acceleration_mean,contrast_rms if not d['gap'] else np.nan,noise_rms,d['eta'],d['common'],fps,refn,f.tests,int(d['gap'])])
                row=[t-start,frame_count,y.shape[1],y.shape[0],d['dt'],raw_mean,filtered_mean,contrast_rms,noise_rms,rms(d['velocity']),rms(d['acceleration']),d['common'],d['eta'],float(d['saturated'].mean()),refn,f.tests,int(f.alive.sum()),int(d['gap']),velocity_mean,acceleration_mean]
                csvout.writerow(row)
                if t-last>=.5:
                    file.flush()
                    print(f'{fps:5.1f} FPS | {y.shape[1]}x{y.shape[0]} | Contrast RMS {row[7]:.4f} ADU | Noise RMS {row[8]:.4f} ADU | {status}',flush=True)
                    last=t
                if not args.headless:
                    panel=dashboard(cv2,d,f,status,full_scale,f.reference is not None,fps,y.shape,reference.n if reference else 0,scale)
                    cv2.imshow('UCO ultra precision',panel)
                    cv2.imshow('Optical phase space',sphere.render(cv2,recent))
                    if chart_dirty or t-chart_last >= 1/args.chart_fps:
                        cv2.imshow('UCO / UFTI precision optical chart',chart.render(cv2))
                        chart_last=t; chart_dirty=False
                    key=cv2.waitKey(1)&255
                    if key in (27,ord('q')): break
                    if key==ord('r'):
                        capture_ref=args.reference_frames; reference=None; f.set_reference(None); recent.clear(); chart.clear(); chart_dirty=True
                    if key==ord('n'):
                        capture_ref=0; reference=None; f.set_reference(None); recent.clear(); chart.clear(); chart_dirty=True
                    if key in (ord('+'),ord('=')): scale=max(.01,scale/1.5)
                    if key==ord('-'): scale=min(full_scale,scale*1.5)
                    if key==ord('['): chart.seconds=max(.25,chart.seconds/2); chart_dirty=True
                    if key==ord(']'): chart.seconds=min(600.,chart.seconds*2); chart_dirty=True
                    if key==ord('c'): chart.clear(); chart_dirty=True
                if args.frames and frame_count>=args.frames: break
        except KeyboardInterrupt: pass
        finally:
            cap.release()
            if not args.headless: cv2.destroyAllWindows()
    print('Aggregate CSV:',output)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=480)
    p.add_argument('--fps',type=float,default=30)
    p.add_argument('--tau',type=float,default=.12)
    p.add_argument('--noise-floor',type=float,default=.5)
    p.add_argument('--block',type=int,default=60)
    p.add_argument('--max-gap',type=float,default=.2)
    p.add_argument('--reference-frames',type=int,default=120)
    p.add_argument('--auto-reference',action='store_true')
    p.add_argument('--camera-exposure',type=float,default=None)
    p.add_argument('--display-scale',type=float,default=5.)
    p.add_argument('--full-scale',type=float,default=None)
    p.add_argument('--frames',type=int,default=0)
    p.add_argument('--output',default='uco_optical_summary.csv')
    p.add_argument('--chart-seconds',type=float,default=20.,help='Initial visible chart history (0.25-600 seconds).')
    p.add_argument('--chart-fps',type=float,default=15.,help='Chart redraw rate, independent of camera sampling.')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if not all(np.isfinite(x) and x>0 for x in [a.width,a.height,a.fps,a.tau,a.noise_floor,a.block,a.max_gap,a.display_scale,a.chart_fps]) or not .25<=a.chart_seconds<=600 or a.reference_frames<2 or a.frames<0 or (a.full_scale is not None and (not np.isfinite(a.full_scale) or a.full_scale<=0)):
        p.error('Invalid acquisition or filter settings')
    if a.self_test: self_test(); chart_self_test()
    else: run(a)

if __name__=='__main__':
    main()
