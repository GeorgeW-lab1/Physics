#!/usr/bin/env python3
"""Live two-polariser temporal reconstruction (George Wagenknecht concepts).

UCO: causal mask on estimated sensor-event times; independent common-mode
projector and orthogonal residual. UFTI: finite quotient of reconstruction
hypotheses and nested falsification sets, using prequential optical forecasts.
No stored image frames, no invented samples in acquisition gaps.
Camera placed downward, flat, with some visibile light perpendicular to the screen.

This is classical, approximate optical signal processing, not photon counting,
quantum tomography, a multiverse test, or proof of a causal optical interaction.
Install: python -m pip install numpy opencv-python
Run:     python polariser_uco_live.py
Test:    python polariser_uco_live.py --self-test
"""
import argparse
import csv
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import numpy as np

C_LIGHT = 299792458.0
EPS = 1e-12
CHANNELS = 4
E = np.ones((CHANNELS, 1), dtype=float)  # specified before viewing data
P = E @ np.linalg.pinv(E)
Q = np.eye(CHANNELS) - P

@dataclass(frozen=True)
class Event:
    t: float                  # estimated exposure-end time, seconds
    row_m: float              # estimated sensor row position, metres
    frame: int                # common arrival timestamp cancels within frame


def causal(event, source, frame_unc, row_unc, position_unc):
    """Return -1 rejected, 0 indeterminate, 1 admissible under assumptions.
    Use bounds, not a claim that a sensor row physically influences another.
    frame_unc and row_unc are per-event uncertainty bounds, in seconds.
    """
    dt = event.t - source.t
    uncertainty = 2 * row_unc + (0 if event.frame == source.frame else 2 * frame_unc)
    d = abs(event.row_m - source.row_m)
    if dt + uncertainty < max(0., d - 2*position_unc)/C_LIGHT:
        return -1
    if dt - uncertainty >= (d + 2*position_unc)/C_LIGHT:
        return 1
    return 0


def project(v):
    supported = P @ v; residual = Q @ v
    energy = float(v @ v)
    eta = float(supported @ supported / energy) if energy > EPS else np.nan
    return supported, residual, eta


@dataclass(frozen=True)
class Model:
    name: str
    lam: float
    trend: float
    raw: bool = False


# Finite quotient: models identified by (raw, lambda, trend), not a name,
# ordering, or choice of sign/scale of the common-mode evidence basis E.
MODELS = (Model('raw', 0., 0., True),) + tuple(
    Model(f'L{lam:g}-T{trend:g}', lam, trend)
    for lam in (.001, .02, .2, 2.) for trend in (0., .5, 1.)
)
assert len({(m.raw,m.lam,m.trend) for m in MODELS}) == len(MODELS)


class SurvivorSet:
    """S[n+1] = S[n] intersect A[n], even if the intersection is empty.
    Independent blocks are scored on next-observation forecasts made without y.
    Acceptance sets use prespecified tolerance relative to raw persistence.
    Repeated blocks are a heuristic stress test, not statistical proof.
    """
    def __init__(self, block, tolerance, absolute):
        self.block = block; self.tolerance = tolerance; self.absolute = absolute
        self.alive = np.ones(len(MODELS), dtype=bool)
        self.tests = 0; self.last_rmse = np.full(len(MODELS), np.nan)
        self.total_squared = np.zeros(len(MODELS)); self.total_n = 0
        self.clear_block()

    def clear_block(self):
        self.n = 0; self.sq = np.zeros(len(MODELS)); self.base_sq = 0.

    def observe(self, forecast, y, baseline):
        self.sq += np.mean((forecast-y)**2, axis=1)
        self.base_sq += float(np.mean((baseline-y)**2))
        self.n += 1
        if self.n < self.block:
            return
        self.last_rmse = np.sqrt(self.sq/self.n)
        threshold = math.sqrt(self.base_sq/self.n)*(1+self.tolerance)+self.absolute
        self.alive &= self.last_rmse <= threshold
        self.total_squared += self.sq; self.total_n += self.n
        self.tests += 1; self.clear_block()

    def winner(self):
        idx = np.flatnonzero(self.alive)
        if not len(idx): return None
        if not self.total_n: return 0 if self.alive[0] else int(idx[0])
        return int(idx[np.argmin(self.total_squared[idx])])


class InverseExposure:
    """Causal regularized inversion of a rectangular exposure kernel.
    x is modeled as piecewise constant between available exposure endpoints.
    For y = a*x + b, xhat = argmin[(a*x+b-y)^2 + lam*(x-prior)^2].
    b is the contribution of earlier modeled segments that pass UCO.
    A gap or unknown past exposure support triggers a raw fallback, not invented
    samples. The current observation never enters its own validation forecast.
    """
    def __init__(self, exposure, max_gap, cadence, frame_unc, row_unc, pos_unc, tests):
        self.exposure = exposure; self.max_gap = max_gap; self.cadence = cadence
        self.frame_unc = frame_unc; self.row_unc = row_unc; self.pos_unc = pos_unc
        self.tests = tests
        self.lam = np.array([m.lam for m in MODELS])[:, None]
        self.trend = np.array([m.trend for m in MODELS])[:, None]
        self.reset()

    def reset(self):
        self.segments = deque(); self.prev = None; self.prev_y = None
        self.prev_x = None; self.slope = None; self.prev_dt = None

    def mask(self, current, source):
        return causal(current, source, self.frame_unc, self.row_unc, self.pos_unc)

    def start(self, event, y):
        self.reset()
        x = np.repeat(y[None,:], len(MODELS), axis=0)
        self.segments.append((event.t-min(self.cadence,self.exposure), event, x.copy()))
        self.prev = event; self.prev_y = y.copy(); self.prev_x = x; self.slope = np.zeros_like(x)
        return x, False, 0, 0, True

    def update(self, event, y):
        if self.prev is None: return self.start(event, y)
        dt = event.t-self.prev.t
        if dt <= 0 or dt > self.max_gap:
            return self.start(event, y)
        lo = event.t-self.exposure
        while self.segments and self.segments[0][1].t <= lo:
            self.segments.popleft()
        a = min(dt,self.exposure)/self.exposure  # current unknown segment fraction
        b = np.zeros_like(self.prev_x)
        coverage = 0.; allowed = 0; uncertain = 0; prev_checked = False
        for begin, old, x in self.segments:
            width = max(0., min(event.t,old.t)-max(lo,begin))/self.exposure
            if width <= 0: continue
            membership = self.mask(event,old)
            prev_checked |= old == self.prev
            if membership == 1:
                b += width*x; coverage += width; allowed += 1
            else:
                uncertain += 1
        prev_ok = self.mask(event,self.prev) == 1
        complete = prev_ok and abs(a+coverage-1.) <= 1e-6
        if complete:
            prior = np.clip(self.prev_x + self.trend*self.slope*dt, 0., 255.)
            prior[0] = self.prev_y
            predicted_y = np.clip(a*prior+b, 0.,255.)
            predicted_y[0] = self.prev_y  # explicit raw persistence benchmark
            self.tests.observe(predicted_y, y, self.prev_y)
            x = np.clip((a*(y-b)+self.lam*prior)/(a*a+self.lam),0.,255.)
            x[0] = y
        else:
            x = np.repeat(y[None,:],len(MODELS),axis=0)
        self.slope = ((x-self.prev_x)/dt if complete else np.zeros_like(x))
        self.segments.append((self.prev.t,event,x.copy()))
        self.prev = event; self.prev_x = x; self.prev_y = y.copy(); self.prev_dt = dt
        return x, complete, allowed+int(prev_ok and not prev_checked), uncertain+int(not prev_ok and not prev_checked), False


class RecursiveModes:
    """Four temporal filter features; participation ratio of EW covariance.
    These are classical filter-feature modes, NOT Schmidt or photon modes.
    """
    def __init__(self, cadence, memory=1.5):
        self.tau = cadence*np.array([1.,2.,4.,8.]); self.memory = memory
        self.reset()

    def reset(self):
        self.low = None; self.t = None; self.mu = np.zeros(4); self.cov = np.zeros((4,4)); self.age = 0.
        self.raw_mu = None; self.raw_var = 0.; self.power = np.nan
        self.eta_num = self.eta_den = 0.

    def update(self, event, common, raw, innovation, reset_filters=False):
        if self.t is None or reset_filters or event.t <= self.t:
            self.low = np.full(4,common); self.t = event.t
            if self.raw_mu is None: self.raw_mu=raw; self.power=raw
            return
        dt=event.t-self.t; self.t=event.t
        self.low += -np.expm1(-dt/self.tau)*(common-self.low)
        features=np.diff(np.r_[self.low[::-1], common])[::-1]
        beta=-math.expm1(-dt/self.memory)
        delta=features-self.mu; self.mu+=beta*delta
        self.cov=(1-beta)*self.cov+beta*(1-beta)*np.outer(delta,delta)
        self.age+=dt
        r=raw-self.raw_mu; self.raw_mu+=beta*r
        self.raw_var=(1-beta)*self.raw_var+beta*(1-beta)*r*r
        self.power=self.raw_mu
        supported,_,_=project(innovation)
        self.eta_num=(1-beta)*self.eta_num+beta*float(supported@supported)
        self.eta_den=(1-beta)*self.eta_den+beta*float(innovation@innovation)

    def metrics(self):
        eig=np.maximum(np.linalg.eigvalsh(self.cov)[::-1],0.)
        p=eig/eig.sum() if eig.sum()>EPS else np.zeros(4)
        dim=1./float(p@p) if p.sum()>0 and self.age>=.5 else np.nan
        eta=self.eta_num/self.eta_den if self.eta_den>EPS else np.nan
        return dim,p,float(eig.sum()),float(eta)


def extract(gray, arrival, frame_id, readout, sensor_height, rows, reverse):
    """No frame buffering. Four horizontal ROIs per sampled row. In fallback
    mode, four vertical stripes averaged over central ROI at one timestamp.
    """
    h,w=gray.shape
    if h<4 or w<16: raise ValueError('Camera image too small')
    x0,x1=w//4,3*w//4
    edges=np.linspace(x0,x1,5,dtype=int)
    if readout <= 0:
        y0,y1=h//4,3*h//4
        yield Event(arrival,0.,frame_id),np.array([gray[y0:y1,a:b].mean() for a,b in zip(edges,edges[1:])])
        return
    indices=np.unique(np.linspace(0,h-1,min(rows,h)).round().astype(int))
    if reverse: indices=indices[::-1]
    for r in indices:
        frac=r/(h-1); progress=1-frac if reverse else frac
        t=arrival-readout*(1-progress)
        y=np.array([gray[r,a:b].mean() for a,b in zip(edges,edges[1:])])
        yield Event(t,frac*sensor_height,frame_id),y


def fmt(x, precision=3):
    return f'{x:.{precision}f}' if np.isfinite(x) else '--'


def self_test():
    assert causal(Event(1.,0.,0),Event(0.,0.,0),0,0,0)==1
    assert causal(Event(0.,1.,0),Event(1.,0.,0),0,0,0)==-1
    assert causal(Event(1e-9,0.,0),Event(0.,1.,0),0,0,0)==-1
    assert causal(Event(1e-6,0.,0),Event(0.,0.,0),0,1e-6,0)==0
    v=np.array([1.,2.,3.,4.]); a,b,eta=project(v)
    assert np.allclose(a+b,v) and abs(a@b)<1e-10 and 0<=eta<=1
    tests=SurvivorSet(2,.10,.1)
    y=np.full(4,100.); forecast=np.tile(y,(len(MODELS),1)); forecast[-1]+=20
    for _ in range(2): tests.observe(forecast,y,y)
    assert not tests.alive[-1] and tests.tests==1
    for _ in range(2): tests.observe(np.tile(y,(len(MODELS),1)),y,y)
    assert not tests.alive[-1] and tests.tests==2
    # A known two-sample exposure, no future samples in reconstruction.
    dt=.01; tests=SurvivorSet(10,.25,2.)
    inv=InverseExposure(2*dt,3*dt,dt,0,0,0,tests)
    old=100.; errors=[]; valid_n=0
    for k in range(600):
        true=100+20*math.sin(2*math.pi*2*k*dt)
        observed=np.full(4,(true+old)/2)
        models,ok,_,_,_=inv.update(Event(k*dt,0.,k),observed)
        if ok and k>50:
            errors.append([models[1,0]-true, observed[0]-true]); valid_n+=1
        old=true
    rms=np.sqrt(np.mean(np.array(errors)**2,axis=0))
    assert valid_n>400 and rms[0]<rms[1],rms
    _,ok,_,_,gap=inv.update(Event(10.,0.,1000),np.full(4,90.)); assert gap and not ok
    gray=np.tile(np.arange(20)[:,None],(1,40))
    for reverse in (False,True):
        ev=list(extract(gray,1.,0,.015,.005,20,reverse)); assert len(ev)==20
        assert all(a[0].t<b[0].t for a,b in zip(ev,ev[1:]))
    modes=RecursiveModes(.01)
    for k in range(500):
        common=100+10*math.sin(k*.1); modes.update(Event(k*.01,0.,k),common,common,np.ones(4))
    dim,_,_,eta=modes.metrics(); assert 1<=dim<=4+1e-10 and abs(eta-1)<1e-10
    print('PASS: causal bounds, orthogonal decomposition, nested survivors, exposure inversion, gap handling, row order, recursive dimensionality.')
    print(f'Synthetic 2-sample exposure: inverse RMSE {rms[0]:.4f} ADU, raw RMSE {rms[1]:.4f} ADU (fixed candidate, not webcam data).')


def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camera',type=int,default=0); p.add_argument('--fps',type=float,default=30)
    p.add_argument('--exposure-ms',type=float,default=8.,help='Exposure model duration; default is an assumption, not a camera measurement.')
    p.add_argument('--readout-ms',type=float,default=0.,help='Calibrated first-to-last row exposure-end offset; 0 = frame timing only.')
    p.add_argument('--rows',type=int,default=48); p.add_argument('--reverse-rows',action='store_true')
    p.add_argument('--sensor-height-mm',type=float,default=5.,help='Assumed active sensor height; replace with datasheet value.')
    p.add_argument('--position-uncertainty-mm',type=float,default=.1)
    p.add_argument('--frame-uncertainty-ms',type=float,default=5.,help='Assumed per-event inter-frame timestamp error bound.')
    p.add_argument('--row-uncertainty-us',type=float,default=20.,help='Assumed per-event relative row timing error bound.')
    p.add_argument('--block',type=int,default=120,help='Valid prequential samples per acceptance test.')
    p.add_argument('--tolerance',type=float,default=.15); p.add_argument('--absolute-adu',type=float,default=1.)
    p.add_argument('--camera-exposure',type=float,default=None,help='Optional backend-specific camera exposure setting; not milliseconds.')
    p.add_argument('--gap-mm',type=float,default=0.); p.add_argument('--angle',type=int,default=90)
    p.add_argument('--headless',action='store_true',help='Console + CSV, no display. Geometry labels fixed at CLI values.')
    p.add_argument('--stream',action='store_true',help='Also log all timestamped four-channel raw/reconstruction samples.')
    p.add_argument('--stability',type=float,default=.18,help='Smoothing time in seconds; larger is steadier.')
    p.add_argument('--sphere-center', type=float, nargs=3, default=(0.,0.,0.), metavar=('X','Y','Z'), help='Hypothetical global centre; arbitrary finite coordinates.')
    p.add_argument('--sphere-radius', type=float, default=1., help='Positive phase-space scale.')
    p.add_argument('--output',default='polariser_uco'); p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if not np.all(np.isfinite(a.sphere_center)) or not np.isfinite(a.sphere_radius) or a.sphere_radius <= 0:
        p.error("Sphere centre must be finite and radius positive and finite.")
    if (not np.isfinite(a.stability) or a.stability<=0 or a.fps<=0 or a.exposure_ms<=0 or not 0<=a.readout_ms<1000/a.fps or a.rows<2 or a.block<2
        or min(a.frame_uncertainty_ms,a.row_uncertainty_us,a.position_uncertainty_mm,a.tolerance,a.absolute_adu)<0
        or a.sensor_height_mm<=0 or not 0<=a.gap_mm<=70 or not 0<=a.angle<=180):
        p.error('Invalid timing, model, or geometry parameters.')
    return a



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
            cv2.putText(image,f'X {points[-1,0]:+.3f}  Y {points[-1,1]:+.3f}  Z {points[-1,2]:+.3f}',(18,76),0,.55,(200,230,200),1)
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
            cv2.putText(image,f'Phase-space radius: {np.linalg.norm(points[-1]):.3f}',(18,52),0,.55,(100,255,255),1)
        cv2.putText(image,'LIVE OPTICAL PHASE SPACE',(18,28),0,.7,(230,230,230),1)
        cv2.putText(image,'X: intensity | Y: velocity | Z: acceleration',(18,510),0,.52,(200,200,200),1)
        cv2.putText(image,'Centre (hypothetical): '+', '.join(f'{v:.4g}' for v in self.center),(18,100),0,.48,(200,200,200),1)
        if len(points):
            cv2.putText(image,'Global: '+', '.join(f'{v:.4g}' for v in self.world_points(points[-1])),(18,122),0,.48,(200,200,200),1)
        cv2.putText(image,'Move: A/D X, S/W Y, Z/X Z | H home',(18,535),0,.52,(200,200,200),1)
        return image


def run(a):
    try: import cv2
    except ImportError: raise SystemExit('Install dependencies: python -m pip install numpy opencv-python')
    cap=cv2.VideoCapture(a.camera,cv2.CAP_DSHOW if sys.platform=='win32' else cv2.CAP_ANY)
    if not cap.isOpened(): cap.release(); cap=cv2.VideoCapture(a.camera)
    if not cap.isOpened(): cap.release(); raise SystemExit('Cannot open webcam. Check permissions or --camera 1.')
    cap.set(cv2.CAP_PROP_FPS,a.fps)
    for prop,val in [(cv2.CAP_PROP_AUTO_EXPOSURE,.25),(cv2.CAP_PROP_AUTOFOCUS,0),(cv2.CAP_PROP_AUTO_WB,0)]: cap.set(prop,val)
    if a.camera_exposure is not None: cap.set(cv2.CAP_PROP_EXPOSURE,a.camera_exposure)
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps<=0: fps=a.fps
    readout=a.readout_ms/1000.; exposure=a.exposure_ms/1000.
    if readout>=1/fps: cap.release(); raise SystemExit('Configured readout exceeds reported frame period.')
    cadence=readout/(a.rows-1) if readout else 1/fps
    # Across rolling-shutter gaps, do not infer a continuous waveform.
    max_gap=3*cadence if readout else 3/fps
    tests=SurvivorSet(a.block,a.tolerance,a.absolute_adu)
    inverse=InverseExposure(exposure,max_gap,cadence,a.frame_uncertainty_ms/1000.,a.row_uncertainty_us/1e6,a.position_uncertainty_mm/1000.,tests)
    modes=RecursiveModes(cadence)
    sphere=SignalSphere(a.stability, a.sphere_center, a.sphere_radius)
    name='UCO / UFTI | live polariser stream'; config=(a.gap_mm,a.angle)
    start=time.monotonic(); last=start; frame_id=0; last_x=None; last_model=None
    epoch=1; dark=None; ref=None; previous=None; candidate=False; status="Collecting signal"
    valid_count=0; sample_count=0; accepted_edges=0; uncertain_edges=0
    recent=deque(maxlen=800); trend=deque(maxlen=140)
    outbase=Path(a.output); outbase.parent.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    summary=outbase.with_name(f'{outbase.name}_{stamp}_summary.csv')
    stream=outbase.with_name(f'{outbase.name}_{stamp}_stream.csv')
    print('Classical optical stream. Camera timestamps are estimated from host arrival time.')
    print(f'Mode: {"rolling-shutter (assumed/calibrated parameters)" if readout else "frame timestamp, no sub-frame claim"}; exposure model {a.exposure_ms} ms; FPS {fps:.2f}.')
    print('Disable auto exposure/gain/white balance and use a spatially uniform light field. Check camera settings manually.')
    print('Results:',summary)
    if not a.headless:
        cv2.namedWindow(name,cv2.WINDOW_NORMAL); cv2.resizeWindow(name,1100,735)
        cv2.createTrackbar('Gap x10 mm',name,int(a.gap_mm*10),700,lambda _:None)
        cv2.createTrackbar('Angle deg',name,a.angle,180,lambda _:None)
    sf=None
    try:
        with summary.open('w',newline='',encoding='utf-8') as f:
            fields=['seconds','epoch','gap_mm_manual','angle_deg_manual','sample_mode','model_exposure_ms','model_readout_ms','reported_fps','sampled_rows','frame_uncertainty_ms','row_uncertainty_us','sensor_height_mm','position_uncertainty_mm','block_samples','relative_tolerance','absolute_tolerance_adu','raw_mean_adu','relative_percent','D_temporal','p1','p2','p3','p4','mode_variance','eta_common_mode','residual_fraction','raw_noise_std','survivors','total_models','tests','selected_model','valid_inverse_samples','total_samples','admissible_edges','indeterminate_or_rejected_edges','dark_reference','parallel_reference','status','survivor_names']
            out=csv.writer(f); out.writerow(fields)
            sw=None
            if a.stream:
                sf=stream.open('w',newline='',encoding='utf-8'); sw=csv.writer(sf)
                sw.writerow(['estimated_seconds','frame_id','row_position_m','epoch','gap_mm','angle_deg','inverse_supported','gap_or_start','selected_model']+[f'raw_{i}' for i in range(4)]+[f'reconstructed_{i}' for i in range(4)]+['eta_innovation'])
            while True:
                ok,frame=cap.read(); arrival=time.monotonic()
                if not ok: raise RuntimeError('Camera read failed.')
                frame_id+=1
                new_config=config if a.headless else (cv2.getTrackbarPos('Gap x10 mm',name)/10.,cv2.getTrackbarPos('Angle deg',name))
                if new_config!=config:
                    config=new_config; sphere.reset(); inverse.reset(); modes.reset(); tests.clear_block(); last_x=None; last_model=None; recent.clear(); candidate=False
                gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
                raw=reconstructed=np.full(4,np.nan)
                for event,y in extract(gray,arrival,frame_id,readout,a.sensor_height_mm/1000.,a.rows,a.reverse_rows):
                    x,valid,admitted,uncertain,gap=inverse.update(event,y)
                    idx=tests.winner()
                    reconstructed=x[idx] if idx is not None else y.copy(); raw=y
                    model=MODELS[idx].name if idx is not None else 'none/raw fallback'
                    changed=model!=last_model; innovation=reconstructed-last_x if last_x is not None and not gap and not changed else np.zeros(4)
                    supported,residual,eta=project(innovation)
                    # If selection changes, begin a new dimensionality estimate.
                    if changed: modes.reset(); recent.clear()
                    modes.update(event,float(reconstructed.mean()),float(y.mean()),innovation,gap)
                    last_x=reconstructed.copy(); last_model=model
                    valid_count+=int(valid); sample_count+=1; accepted_edges+=admitted; uncertain_edges+=uncertain
                    if changed: sphere.reset()
                    sphere.update(reconstructed)
                    recent.append((event.t-start,float(y.mean()),float(reconstructed.mean()),gap))
                    if sw: sw.writerow([event.t-start,event.frame,event.row_m,epoch,*config,int(valid),int(gap),model,*y,*reconstructed,eta])
                d,p,var,eta=modes.metrics(); mean=modes.power
                noise=math.sqrt(max(0.,modes.raw_var)); base=dark[0] if dark else 0.
                rel=100*(mean-base)/(ref-base) if ref is not None and ref>base else np.nan
                resolved=(dark is not None and mean-base>max(1.,3*dark[1]) and var>2*dark[2] and np.isfinite(d) and idx is not None)
                if arrival-last>=.5:
                    status='uncalibrated/noise-limited' if not resolved else 'resolved (heuristic)'
                    if idx is None: status='ALL MODELS REJECTED; raw fallback'
                    if resolved:
                        if previous is None or previous[0]!=config or previous[3]!=model:
                            if previous and previous[3]==model and previous[0][1]==config[1] and config[0]>previous[0][0]:
                                candidate=(d>previous[2]+.02 and mean<previous[1]-.5)
                            else: candidate=False
                            previous=(config,mean,d,model)
                        if candidate: status='candidate: D rises, intensity falls'
                    trend.append((rel,d if resolved else np.nan,eta))
                    survivors=';'.join(m.name for m,alive in zip(MODELS,tests.alive) if alive)
                    out.writerow([arrival-start,epoch,*config,'row' if readout else 'frame',a.exposure_ms,a.readout_ms,fps,a.rows if readout else 1,a.frame_uncertainty_ms,a.row_uncertainty_us,a.sensor_height_mm,a.position_uncertainty_mm,a.block,a.tolerance,a.absolute_adu,mean,rel,d,*p,var,eta,1-eta,noise,int(tests.alive.sum()),len(MODELS),tests.tests,model,valid_count,sample_count,accepted_edges,uncertain_edges,base if dark else '',ref if ref is not None else '',status,survivors]); f.flush()
                    if sf: sf.flush()
                    print(f't={arrival-start:8.2f}s | I={fmt(mean,2)} ADU | rel={fmt(rel,1)}% | D={fmt(d)} | eta={fmt(eta)} | survive={tests.alive.sum()}/{len(MODELS)} | {model} | {status}',flush=True)
                    last=arrival
                if a.headless: continue
                panel=np.full((710,1100,3),24,np.uint8)
                def label(s,x,y,color=(225,230,235),scale=.56): cv2.putText(panel,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
                def plot(series,x,y,w,h,low,high,col,times=None,breaks=None):
                    cv2.rectangle(panel,(x,y),(x+w,y+h),(65,65,65),1)
                    if len(series)<2: return
                    if times is None: times=np.arange(len(series))
                    span=max(float(times[-1]-times[0]),EPS); lastpt=None
                    for i,(t,val) in enumerate(zip(times,series)):
                        if not np.isfinite(val): lastpt=None; continue
                        point=(int(x+(t-times[0])/span*w),int(y+h-np.clip((val-low)/max(high-low,EPS),0,1)*h))
                        if lastpt is not None and not (breaks is not None and breaks[i]): cv2.line(panel,lastpt,point,col,1,cv2.LINE_AA)
                        lastpt=point
                label('LIVE OPTICAL TEMPORAL STREAM | UCO + UFTI',18,30,scale=.83)
                label(f'{"Rolling row timing (model)" if readout else "Frame timing fallback"} | gap {config[0]:.1f} mm | angle {config[1]} deg | epoch {epoch}',18,58)
                label(f'Intensity: {fmt(mean,2)} ADU | Relative: {fmt(rel,2)}% | D: {fmt(d)} | Evidence eta: {fmt(eta)}',18,87,(140,225,200),.65)
                label(f'Model: {model} | Survivors: {tests.alive.sum()}/{len(MODELS)} | completed tests: {tests.tests} | valid samples: {valid_count}/{sample_count}',18,116)
                label('Optical stream: orange = observed, green = reconstructed (estimated timestamps)',18,146)
                rr=list(recent)
                if rr:
                    tt,raws,recons,gaps=map(list,zip(*rr)); low=min(raws+recons)-1; high=max(raws+recons)+1
                    plot(raws,18,160,1064,195,low,high,(50,170,250),tt,gaps); plot(recons,18,160,1064,195,low,high,(110,235,140),tt,gaps)
                    label(f'{low:.1f} to {high:.1f} ADU | no inter-gap interpolation',18,379)
                label('Relative intensity % (R required)',18,409); label('Resolved dimensionality (1-4)',385,409); label('Common-mode evidence alignment',750,409)
                tr=list(trend)
                if tr:
                    a1,a2,a3=map(list,zip(*tr)); plot(a1,18,420,340,105,0,max([100]+[z for z in a1 if np.isfinite(z)]),(50,170,250)); plot(a2,385,420,340,105,1,4,(110,235,140)); plot(a3,750,420,332,105,0,1,(230,190,120))
                for j,weight in enumerate(p):
                    x0=18+j*268; label(f'Mode {j+1}: {weight:.1%}',x0,553); cv2.rectangle(panel,(x0,563),(x0+int(245*weight),577),(110,200,140),-1)
                label(f'UCO admissible edges: {accepted_edges} | uncertain/rejected: {uncertain_edges} | residual: {fmt(1-eta)}',18,608)
                label(status,18,632,(120,225,230))
                label('B dark reference | R parallel reference | C clear plots | N new falsification epoch | Q quit',18,654)
                label('No image buffers. Uniform illumination required; calibrated timing needed for sub-frame claims.',18,677,(160,170,180))
                label('Classical variance only. Neither evidence alignment nor survivor count proves quantum correlations.',18,700,(160,170,180))
                cv2.imshow('Optical signal sphere',sphere.render(cv2,recent))
                cv2.imshow(name,panel); key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                moves = {ord('a'):(-1,0,0),ord('d'):(1,0,0),ord('s'):(0,-1,0),ord('w'):(0,1,0),ord('z'):(0,0,-1),ord('x'):(0,0,1)}
                if key in moves: sphere.move(np.array(moves[key])*sphere.radius)
                if key == ord('h'): sphere.center = np.asarray(a.sphere_center, dtype=float)
                if key==ord('b') and modes.age>=1 and np.isfinite(var):
                    dark=(mean,noise,var); ref=None; previous=None; candidate=False
                    sphere.reset(); epoch+=1; tests=SurvivorSet(a.block,a.tolerance,a.absolute_adu); inverse.tests=tests
                    modes.reset(); inverse.reset(); last_x=None; last_model=None; recent.clear(); trend.clear()
                    valid_count=sample_count=accepted_edges=uncertain_edges=0
                    print('Dark captured; new falsification epoch. Uncover lens and wait for a new measurement.')
                if key==ord('r') and modes.age>=1:
                    ref=mean; previous=None; candidate=False; trend.clear(); recent.clear()
                    sphere.reset(); epoch+=1; tests=SurvivorSet(a.block,a.tolerance,a.absolute_adu); inverse.tests=tests
                    modes.reset(); inverse.reset(); last_x=None; last_model=None
                    valid_count=sample_count=accepted_edges=uncertain_edges=0
                    print('Parallel intensity reference captured; new falsification epoch.')
                if key==ord('c'): recent.clear(); trend.clear(); sphere.reset()
                if key==ord('n'):
                    sphere.reset(); epoch+=1; tests=SurvivorSet(a.block,a.tolerance,a.absolute_adu); inverse.tests=tests
                    inverse.reset(); modes.reset(); last_x=None; last_model=None; previous=None; candidate=False; recent.clear(); trend.clear(); valid_count=sample_count=accepted_edges=uncertain_edges=0
                    dark=ref=None
                    print('New falsification epoch: fresh hypothesis set, not a reversal of previous rejection.')
    except KeyboardInterrupt: pass
    finally:
        if sf: sf.close()
        cap.release()
        if not a.headless: cv2.destroyAllWindows()


if __name__=='__main__':
    args=arguments()
    if args.self_test:
        self_test()
        sphere=SignalSphere(); sphere.update(np.full(4,100.))
        assert np.allclose(sphere.points[-1],[0,0,100/255])
        sphere.update(np.full(4,200.))
        assert np.allclose(sphere.points[-1],[0,0,200/255])
        assert np.linalg.norm(sphere.points[-1]-sphere.points[-2]) > .3
        sphere.update(np.zeros(4)); assert np.allclose(sphere.points[-1],0)
        assert np.allclose(sphere.basis @ sphere.basis.T,np.eye(3))
        sphere.update([255,0,0,0]); assert np.linalg.norm(sphere.points[-1])<=1
        import cv2
        assert sphere.render(cv2).shape == (560,650,3)
        rr=[(k*.03,100,100+.01*np.sin(k*.3)+.004*np.cos(k*.71),False) for k in range(100)]
        pts=sphere.phase_points(rr)
        assert np.all(np.ptp(pts,axis=0)>.001)
        assert np.linalg.matrix_rank(pts-pts.mean(axis=0))==3
        assert np.allclose(sphere.phase_points([(k*.03,100,100,False) for k in range(20)]),0)
        assert len(sphere.phase_points(rr+[(4,100,100,True)]))==0
        a=sphere.render(cv2,rr); b=sphere.render(cv2,rr[:-1])
        assert not np.array_equal(a[100:480],b[100:480])
        assert np.max(np.linalg.norm(np.diff(pts,axis=0),axis=1)) < .2
        translated=SignalSphere(center=(100.,-200.,300.), radius=2.)
        assert np.allclose(translated.world_points([.5,0,-.5]),[101,-200,299])
        translated.move([1,2,3])
        assert np.allclose(translated.center,[101,-198,303])
        print('PASS: arbitrary sphere translation and scale')
        print('PASS: smoothed three-axis phase space, constant signal, gap reset, visible rendering')
    else: run(args)
