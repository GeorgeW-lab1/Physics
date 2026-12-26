#!/usr/bin/env python3
"""Optical effective-qubit subset search: one product-state register, no
greedy, DP, SMT, or other solving backend. Exact arithmetic verifies samples.
Optical intensity features are classical Bloch encodings, not physical qubits.
The probability evolution and measurements are simulated on a classical CPU.
"""
import argparse, json, math, random, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
class Grid:
    def __init__(self, rows, cols, tau):
        self.rows, self.cols, self.tau = rows, cols, tau
        self.r = np.zeros((rows, cols, 3), np.float32)
        self.t = None
    def update(self, gray, t):
        if gray.shape[0] < self.rows or gray.shape[1] < self.cols:
            raise ValueError('Grid exceeds camera resolution; reduce grid or increase resolution')
        if gray.shape == (self.rows,self.cols):
            y = gray.astype(np.float32)/255
        else:
            import cv2
            y = cv2.resize(gray.astype(np.float32), (self.cols,self.rows), interpolation=cv2.INTER_AREA)/255
        if self.t is None or not 0 < t-self.t <= 1:
            self.s=y.copy(); self.base=y.copy(); self.v=np.zeros_like(y); self.a=np.zeros_like(y); self.r.fill(0); self.t=t; return
        dt=t-self.t; self.t=t; k=-np.expm1(-dt/self.tau)
        old=self.s.copy(); self.s+=k*(y-self.s)
        oldv=self.v.copy(); self.v+=k*((self.s-old)/dt-self.v)
        self.a+=k*((self.v-oldv)/dt-self.a)
        self.base+=-np.expm1(-dt/(8*self.tau))*(self.s-self.base)
        target=np.tanh(np.stack((self.s-self.base,self.v*self.tau,self.a*self.tau**2),axis=-1)/.01)
        target/=np.maximum(1,np.linalg.norm(target,axis=-1,keepdims=True))
        self.r+=k*(target-self.r)
    def metrics(self):
        l=np.minimum(1,np.linalg.norm(self.r,axis=-1).astype(np.float64)); p=(1+l)/2; q=1-p
        return float(np.mean((1+l*l)/2)), float(np.sum(-p*np.log2(np.maximum(p,1e-300))-q*np.log2(np.maximum(q,1e-300))))





def capture_banks(read_frame,requested_rows,requested_cols,required,warmup,stride,tau,
                  on_frame=None,verbose=True):
    """Capture consecutive temporal banks; never upscale the actual frame."""
    gray,t=read_frame()
    if gray.ndim!=2 or not gray.size: raise RuntimeError("Camera returned an invalid frame")
    actual_rows,actual_cols=gray.shape
    rows=min(requested_rows,actual_rows); cols=min(requested_cols,actual_cols)
    cells=rows*cols
    banks=max(1,(required+cells-1)//cells)
    if verbose:
        print(f"Actual camera resolution: {actual_cols} x {actual_rows}",flush=True)
        print(f"Requested grid: {requested_cols} x {requested_rows} | active optical grid: {cols} x {rows}",flush=True)
        print(f"Optical cells per bank: {cells:,} | logical banks: {banks:,} | logical capacity: {banks*cells:,}",flush=True)
    g=Grid(rows,cols,tau)
    g.update(gray,t)
    def advance():
        gray,t=read_frame()
        if gray.shape[0]<rows or gray.shape[1]<cols:
            raise RuntimeError("Camera resolution changed during capture; restart or keep a fixed camera mode")
        g.update(gray,t)
        if on_frame is not None: on_frame(g)
    # Warm up temporal filter with at least two actual measurements.
    for i in range(max(2,warmup)-1): advance()
    # Allocate independent software slots, initialized by distinct time samples.
    optical=np.empty((banks*cells,3),np.float32)
    for bank in range(banks):
        if bank:
            for _ in range(stride): advance()
        optical[bank*cells:(bank+1)*cells]=g.r.reshape(-1,3)
        if verbose and (bank==0 or bank+1==banks or (bank+1)%16==0):
            print(f"Captured bank {bank+1:,}/{banks:,}",flush=True)
    magnitudes=np.minimum(1,np.linalg.norm(optical,axis=1).astype(np.float64))
    p=(1+magnitudes)/2; q=1-p
    meta={"camera_width":actual_cols,"camera_height":actual_rows,
          "grid_rows":rows,"grid_cols":cols,"optical_cells":cells,
          "logical_banks":banks,"logical_optical_slots":len(optical),
          "encoded_purity":float(np.mean((1+magnitudes*magnitudes)/2)),
          "encoded_entropy":float(np.sum(-p*np.log2(np.maximum(p,1e-300))-q*np.log2(np.maximum(q,1e-300))))}
    return optical,meta

def optical_register(a,required):
    rng=np.random.default_rng(a.seed)
    cap=None; cv2=None; counter=0
    if not a.demo:
        try: import cv2
        except ImportError: raise SystemExit("Install opencv-python, or use --demo")
        cap=cv2.VideoCapture(a.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,a.height)
        if not cap.isOpened():
            cap.release(); raise SystemExit("Cannot open camera")
    start=time.monotonic()
    def read_frame():
        nonlocal counter
        if cap is None:
            # Simulate the requested actual sensor resolution, not an upscaled grid.
            gray=rng.integers(0,256,(min(a.rows,a.height),min(a.cols,a.width)),dtype=np.uint8)
            t=counter/30
        else:
            ok,frame=cap.read()
            if not ok: raise RuntimeError("Camera read failed")
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
            t=time.monotonic()-start
        counter+=1
        return gray,t
    def show(g):
        if cap is not None and not a.headless:
            im=np.uint8(np.clip((g.r+1)*127.5,0,255))
            cv2.imshow("Optical multiplexed subset grid",cv2.resize(im,(768,768),interpolation=cv2.INTER_NEAREST))
            if cv2.waitKey(1)&255 in (27,ord("q")): raise KeyboardInterrupt
    try:
        optical,meta=capture_banks(read_frame,a.rows,a.cols,max(required,1),a.frames,a.bank_stride,a.stability,show)
    finally:
        if cap is not None:
            cap.release()
            if not a.headless: cv2.destroyAllWindows()
    meta["optical_source"]="synthetic" if a.demo else "webcam"
    print(f"{meta['logical_optical_slots']:,} logical optical-state slots | purity {meta['encoded_purity']:.5f} | entropy {meta['encoded_entropy']:.2f}",flush=True)
    return optical,meta


def preprocess(values,target):
    # Convert signed weights to nonnegative weights using variable complementation.
    negatives={i for i,v in enumerate(values) if v<0}
    total=sum(abs(v) for v in values)
    t=target+sum(-values[i] for i in negatives)
    if t<0 or t>total: return None,"target outside exact attainable interval"
    invert=t>total-t
    if invert: t=total-t
    groups=defaultdict(list)
    for i,v in enumerate(values):
        w=abs(v)
        if 0<w<=t: groups[w].append(i)
    if t==0: return (0,{},invert,negatives,1),""
    if sum(w*len(ids) for w,ids in groups.items())<t:
        return None,"eligible weights have insufficient total"
    gcd=math.gcd(*groups) if groups else 0
    if gcd==0 or t%gcd: return None,"GCD divisibility contradiction"
    return (t//gcd,{w//gcd:ids for w,ids in groups.items()},invert,negatives,gcd),""

def restore(ids,values,invert,negatives):
    selected=set(ids)
    if invert: selected=set(range(len(values)))-selected
    return sorted(selected.symmetric_difference(negatives))

def chunks(groups,t):
    # Binary multiplicity decomposition: O(log count) chunks per equal weight.
    # Chunks use disjoint original indices, so each occurrence is selectable once.
    result=[]
    for w,ids in groups.items():
        count=min(len(ids),t//w); pos=0; power=1
        while count:
            k=min(count,power)
            result.append((k*w,ids[pos:pos+k]))
            count-=k; pos+=k; power*=2
    return sorted(result,key=lambda x:x[0],reverse=True)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))

def logit(p):
    p=np.clip(p,1e-12,1-1e-12)
    return np.log(p)-np.log1p(-p)

class QubitRegister:
    """Mixed product qubits. Optical XYZ vectors directly initialize rho.
    A fixed orthonormal basis puts all three optical channels into the
    measured Z component. Feedback modifies measurement probabilities via
    normalized diagonal filtering, preserving positivity and coherence phase.
    """
    def __init__(self,optical,m):
        if m>len(optical): raise ValueError("Insufficient optical cells for compressed variables")
        if m<=0: raise ValueError("Empty register")
        edges=np.arange(m+1,dtype=np.int64)*len(optical)//m
        vectors=np.add.reduceat(optical,edges[:-1],axis=0)/np.diff(edges)[:,None]
        z=np.array([1.,1.,1.])/math.sqrt(3)
        x=np.array([1.,-1.,0.])/math.sqrt(2)
        y=np.cross(z,x)
        # Slight depolarization avoids exactly locked zero/one probabilities.
        self.r=.98*(vectors@np.stack([x,y,z]).T)
        self.prior=self.probs.copy()
    @property
    def probs(self):
        return np.clip((1-self.r[:,2])*.5,1e-12,1-1e-12)
    def filter(self,p_new):
        p_old=self.probs; p_new=np.clip(p_new,1e-12,1-1e-12)
        # Exact diagonal density-matrix filter: off-diagonal scales by
        # sqrt(pnew*(1-pnew)/(pold*(1-pold))).
        scale=np.sqrt((p_new*(1-p_new))/(p_old*(1-p_old)))
        self.r[:,:2]*=scale[:,None]
        self.r[:,2]=1-2*p_new
        # Only guard floating point roundoff, not a physical measurement claim.
        self.r/=np.maximum(1,np.linalg.norm(self.r,axis=1,keepdims=True))
    def condition(self,w,target):
        """One scalar diagonal-filter parameter aligns expected sum."""
        base=logit(self.probs)
        lo,hi=-60.,60.
        for _ in range(28):
            mid=(lo+hi)/2
            p=sigmoid(base+mid)
            if np.sum(w*p)<target: lo=mid
            else: hi=mid
        self.filter(sigmoid(base+(lo+hi)/2))
    def feedback(self,elite,rate,anchor):
        p=(1-rate-anchor)*self.probs+rate*elite+anchor*self.prior
        self.filter(p)
    def metrics(self):
        r=np.minimum(1,np.linalg.norm(self.r,axis=1))
        p=(1+r)/2; q=1-p
        return float(np.mean((1+r*r)/2)),float(np.sum(-p*np.log2(np.maximum(p,1e-300))-q*np.log2(np.maximum(q,1e-300))))

def qubit_search(t,packed,optical,a,deadline,verbose):
    n=len(packed)
    if n>len(optical):
        return "unknown",None,{"reason":f"{n:,} decision qubits require more than {len(optical):,} optical cells",
                               "active_qubits":n,"samples":0,"iterations":0,"best_error":None}
    weights=[w for w,_ in packed]
    largest=max(weights)
    scaled=np.asarray([w/largest for w in weights],dtype=np.float64)
    scaled_target=t/largest
    reg=QubitRegister(optical,n)
    # Initial probability tilt prefers smaller chunk weights, while retaining
    # each optical state's relative measurement bias.
    reg.filter(sigmoid(logit(reg.probs)-1.5*np.log(np.maximum(scaled,1e-300))))
    reg.condition(scaled,scaled_target)
    reg.prior=reg.probs.copy()
    optical_prior=QubitRegister(optical,n).probs.copy()
    use_i64=sum(weights)<=np.iinfo(np.int64).max
    w64=np.array(weights,dtype=np.int64) if use_i64 else None
    rng=np.random.default_rng(a.seed+1)
    batch=min(a.batch,max(1,4000000//n))
    best=None; best_sample=None; samples=0; iterations=0
    last=0.
    if verbose: print(f"Active decision qubits: {n:,} | stored optical-state slots: {len(optical):,} | samples per round: {batch}",flush=True)
    while iterations<a.iterations and time.monotonic()<deadline:
        # Simulate joint measurement of the independent product register.
        bits=rng.random((batch,n))<reg.probs
        if use_i64:
            sums=bits@w64
            errors=np.abs(sums-t)
            j=int(np.argmin(errors)); error=int(errors[j])
            order=np.argsort(errors,kind="stable")
        else:
            sums=[sum(weights[int(i)] for i in np.flatnonzero(row)) for row in bits]
            errors=[abs(x-t) for x in sums]
            order=sorted(range(batch),key=lambda i:errors[i])
            j=order[0]; error=int(errors[j])
        samples+=batch; iterations+=1
        if best is None or error<best:
            best=error
            best_sample=bits[j].copy()
        if error==0:
            picked=[idx for i in np.flatnonzero(bits[j]) for idx in packed[int(i)][1]]
            if sum(weights[int(i)] for i in np.flatnonzero(bits[j]))!=t:
                raise RuntimeError("Measurement verification failed")
            purity,entropy=reg.metrics()
            return "sat",picked,{"reason":"exact measured subset","active_qubits":n,"samples":samples,
                  "iterations":iterations,"best_error":"0","register_purity":purity,"register_entropy":entropy}
        k=max(1,int(batch*a.elite))
        elite=bits[order[:k]].mean(axis=0)
        # Measurement feedback alternates a global product-state distribution
        # with optically modulated, local rotations around the best measured
        # state. Each new candidate is STILL a sampled qubit register.
        if iterations%8!=0:
            radius=max(best,1)/largest
            importance=np.power(1+np.minimum(scaled/max(radius,1e-300),1e150),-1.5)
            importance*=.5+optical_prior
            mutation=np.minimum(.35,2*importance/max(importance.sum(),1e-300))
            local=np.where(best_sample,1-mutation,mutation)
            reg.filter(local)
        else:
            reg.filter(reg.prior)
            reg.feedback(elite,a.learning_rate,a.optical_anchor)
            reg.condition(scaled,scaled_target)
        now=time.monotonic()
        if verbose and now-last>=.5:
            purity,entropy=reg.metrics()
            print(f"Qubit rounds {iterations:,} | measurements {samples:,} | best reduced error {best} | purity {purity:.5f} | entropy {entropy:.2f}",flush=True)
            last=now
    purity,entropy=reg.metrics()
    return "unknown",None,{"reason":"measurement budget exhausted; no exact match observed","active_qubits":n,
         "samples":samples,"iterations":iterations,"best_error":None if best is None else str(best),
         "register_purity":purity,"register_entropy":entropy}

def solve(values,target,a,optical,verbose=True):
    start=time.monotonic(); deadline=start+a.timeout
    pre,reason=preprocess(values,target)
    picked=None
    details={"reason":reason,"active_qubits":0,"samples":0,"iterations":0,"best_error":None}
    if pre is None: status="unsat"
    else:
        t,groups,invert,negatives,gcd=pre
        if verbose: print(f"Reduced target {t} | GCD {gcd} | distinct eligible weights {len(groups):,}",flush=True)
        if t==0:
            status,picked="sat",[]; details["reason"]="trivial zero/complement target"
        else:
            packed=chunks(groups,t)
            status,picked,details=qubit_search(t,packed,optical,a,deadline,verbose)
        if status=="sat": picked=restore(picked,values,invert,negatives)
    verified=status=="sat" and len(picked)==len(set(picked)) and all(0<=i<len(values) for i in picked) and sum(values[i] for i in picked)==target
    if status=="sat" and not verified: raise RuntimeError("Exact subset verification failed")
    return {"status":status,"method":"optical effective-qubit probability evolution",
      "items":len(values),"target":str(target),"optical_cells":len(optical),
      "subset_size":len(picked) if picked is not None else None,"verified":verified,
      "seconds":time.monotonic()-start,**details,"selected_indices":picked,
      "selected_values":[str(values[i]) for i in picked] if picked is not None else None}

def read_values(a):
    def integer(x):
        if type(x) is int: return x
        if isinstance(x,str): return int(x.strip(),10)
        raise ValueError("All subset weights must be exact integers (not floats)")
    if a.input:
        raw=Path(a.input).read_text(encoding="utf-8")
        if a.input.lower().endswith(".json"):
            data=json.loads(raw)
            if isinstance(data,dict): return [integer(x) for x in data["values"]],integer(data["target"]) if "target" in data else None
            if not isinstance(data,list): raise ValueError("JSON should be an array or object with values and target")
            return [integer(x) for x in data],None
        return [integer(x) for x in re.split(r"[\s,;]+",raw.strip()) if x],None
    if a.values is not None:
        return [integer(x) for x in re.split(r"[\s,;]+",a.values.strip()) if x],None
    rng=random.Random(a.seed)
    values=[rng.randrange(1,1<<a.value_bits) for _ in range(a.items)]
    indices=rng.sample(range(a.items),min(a.pick,a.items))
    return values,sum(values[i] for i in indices)


def self_test(a):
    from copy import copy
    b=copy(a); b.timeout=5; b.iterations=500
    rng=np.random.default_rng(123)
    optical=rng.normal(size=(512,3))
    optical*=.6/np.maximum(1,np.linalg.norm(optical,axis=1,keepdims=True))
    register=QubitRegister(optical,50)
    before=register.probs.copy()
    register.filter(np.linspace(.1,.9,50))
    assert np.allclose(register.probs,np.linspace(.1,.9,50))
    assert np.max(np.linalg.norm(register.r,axis=1))<=1+1e-12
    assert not np.allclose(before,register.probs)
    # Optical vectors must influence outcome probabilities, not simply RNG seeds.
    assert not np.allclose(QubitRegister(optical,50).probs,QubitRegister(-optical,50).probs)
    r=solve([8,7,6],13,b,optical,False); assert r["verified"] and r["samples"]>0
    r=solve([-7,3,3,9,0,-2,4],7,b,optical,False); assert r["verified"]
    r=solve([2,4,8],3,b,optical,False); assert r["status"]=="unsat"
    m=10**80
    r=solve([6*m+1,4*m+2,3*m+3,2*m+4],7*m+5,b,optical,False); assert r["verified"]
    # Simulate a webcam returning smaller frames than requested, no upsampling.
    clock=[0]
    def fake():
        i=clock[0]; clock[0]+=1
        return rng.integers(0,256,(8,12),dtype=np.uint8),i/30
    banked,meta=capture_banks(fake,1024,1024,1000,3,1,.18,verbose=False)
    assert meta["optical_cells"]==96 and meta["logical_banks"]==11 and len(banked)==1056
    assert clock[0]==13 and np.all(np.linalg.norm(banked,axis=1)<=1.000001)
    assert not np.array_equal(banked[:96],banked[96:192])
    reg=QubitRegister(banked,1000); assert reg.r.shape==(1000,3)
    print("PASS: optical probability feedback, exact verification, undersized frame handling and temporal bank capture")

def main():
    if hasattr(sys,"set_int_max_str_digits"): sys.set_int_max_str_digits(0)
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument("--input",help="JSON array/object or whitespace/comma-separated integers")
    source.add_argument("--values",help="Comma-separated exact integer values")
    p.add_argument("--target",type=int)
    p.add_argument("--items",type=int,default=100000)
    p.add_argument("--value-bits",type=int,default=10)
    p.add_argument("--pick",type=int,default=250)
    p.add_argument("--timeout",type=float,default=60)
    p.add_argument("--iterations",type=int,default=10000)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--elite",type=float,default=.15)
    p.add_argument("--learning-rate",type=float,default=.10)
    p.add_argument("--optical-anchor",type=float,default=.002)
    p.add_argument("--rows",type=int,default=256)
    p.add_argument("--cols",type=int,default=256)
    p.add_argument("--frames",type=int,default=30,help="Initial optical warmup frames")
    p.add_argument("--bank-stride",type=int,default=1,help="New camera frames between stored logical banks")
    p.add_argument("--camera",type=int,default=0)
    p.add_argument("--demo",action="store_true",help="Use a synthetic optical camera stream instead of physical webcam")
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--height",type=int,default=720)
    p.add_argument("--stability",type=float,default=.18)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--headless",action="store_true")
    p.add_argument("--output",default="qubit_subset_results.json")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if (min(a.rows,a.cols,a.frames,a.bank_stride,a.width,a.height,a.items,a.value_bits,a.batch,a.iterations)<=0 or
        a.pick<0 or a.seed<0 or not math.isfinite(a.stability) or a.stability<=0 or
        not math.isfinite(a.timeout) or a.timeout<=0 or not 0<a.elite<=1 or
        not 0<a.learning_rate<1 or not 0<=a.optical_anchor<1-a.learning_rate): p.error("Invalid parameters")
    if a.self_test: self_test(a); return
    try:
        values,default_target=read_values(a)
        target=a.target if a.target is not None else default_target
        if target is None: raise ValueError("Specify --target or include target in JSON")
    except (OSError,ValueError,KeyError) as e: p.error(str(e))
    prepared,_=preprocess(values,target)
    required=0
    if prepared is not None:
        t,groups,*_=prepared
        if t: required=sum(min(len(ids),t//w).bit_length() for w,ids in groups.items())
    # Do not retain a second copy of the grouped indices during solving.
    del prepared
    if "groups" in locals(): del groups
    print(f"Required decision slots: {required:,}",flush=True)
    optical,meta=optical_register(a,required)
    print(f"Subset problem | {len(values):,} indices | exact target {target} | effective qubit measurements only",flush=True)
    result=solve(values,target,a,optical)
    result.update(meta)
    with open(a.output,"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ("selected_indices","selected_values")},indent=2))
    print(f"Complete output: {a.output}",flush=True)
    if result["status"]=="unknown": raise SystemExit(2)
    if result["status"]=="unsat": raise SystemExit(3)

if __name__=="__main__": main()
