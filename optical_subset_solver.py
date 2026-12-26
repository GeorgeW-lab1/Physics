#!/usr/bin/env python3
"""Exact subset-sum for large collections and arbitrary integer coefficients.

Each input index may be selected at most once. Negative integers, duplicates,
and zero values are supported. Bitset DP merges equivalent reachable sums,
rather than enumerating subsets. Symbolic mode uses exact integer constraints.
Optical states are classical encodings and optionally seed solver heuristics.
"""
import argparse, hashlib, json, math, random, re, sys, time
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
    def seed(self):
        return hashlib.sha256(np.rint(self.r*32767).astype('<i2').tobytes()).digest()




def optical_seed(a):
    if a.no_optics:
        return a.seed
    g=Grid(a.rows,a.cols,a.stability)
    rng=np.random.default_rng(a.seed)
    cap=None
    cv2=None
    if a.camera is not None:
        import cv2
        cap=cv2.VideoCapture(a.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,a.height)
        if not cap.isOpened():
            cap.release()
            raise SystemExit("Cannot open camera")
    start=time.monotonic()
    try:
        for i in range(a.frames):
            if cap is None:
                gray=rng.integers(0,256,(a.rows,a.cols),dtype=np.uint8)
                t=i/30
            else:
                ok,frame=cap.read()
                if not ok: raise RuntimeError("Camera read failed")
                gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
                t=time.monotonic()-start
            g.update(gray,t)
            if cap is not None and not a.headless:
                im=np.uint8(np.clip((g.r+1)*127.5,0,255))
                cv2.imshow("Optical subset-solving grid",cv2.resize(im,(768,768),interpolation=cv2.INTER_NEAREST))
                if cv2.waitKey(1)&255 in (27,ord("q")): break
    finally:
        if cap is not None:
            cap.release()
            if not a.headless: cv2.destroyAllWindows()
    purity,entropy=g.metrics()
    print(f"{a.rows*a.cols:,} effective qubits | {('webcam' if cap is not None else 'synthetic')} | purity {purity:.5f} | encoded entropy {entropy:.2f}",flush=True)
    return int.from_bytes(g.seed(),"big")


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

def greedy_solution(t,groups):
    """A verified feasible result is useful; failure is not infeasibility."""
    picked=[]
    for w,ids in sorted(groups.items(),reverse=True):
        k=min(len(ids),t//w)
        if k:
            picked.extend(ids[:k]); t-=k*w
        if not t: return picked
    return None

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

def dp_capacity(t,n,memory_mb,max_target):
    if t>max_target: return False,0,0
    block=max(1,math.isqrt(max(1,n)))
    # Upper-bound the persistent bitset count, including replay in reconstruction.
    states=(n+block-1)//block+block+8
    # Python ints store 30 bits per 4-byte limb on typical 64-bit CPython;
    # use 1 byte per 6 bits as a conservative payload estimate plus object overhead.
    memory=states*((t+6)//6+128)
    return memory<=memory_mb*1024**2,block,memory

def bitset_solve(t,packed,block,deadline,verbose):
    if t==0: return "sat",[],"zero target"
    mask=(1<<(t+1))-1
    reach=1; checkpoints=[]
    total=len(packed); done=0; next_report=time.monotonic()+1
    # Reachability transition: each bit is a sum, not an enumerated subset.
    for start in range(0,total,block):
        checkpoints.append((start,reach))
        for w,_ in packed[start:start+block]:
            if time.monotonic()>=deadline: return "unknown",None,"bitset time budget reached"
            reach |= (reach<<w)&mask
            done+=1
            if (reach>>t)&1: break
            if verbose and time.monotonic()>=next_report:
                print(f"DP chunks {done:,}/{total:,} | highest reachable sum {reach.bit_length()-1:,}",flush=True)
                next_report=time.monotonic()+1
        if (reach>>t)&1: break
    if not (reach>>t)&1: return "unsat",None,"exact reachability exhausted"
    # Replay one block at a time, using checkpoints instead of storing all layers.
    picked=[]; remaining=t
    for start,before in reversed(checkpoints):
        if not remaining: break
        end=min(start+block,done)
        states=[before]
        for w,_ in packed[start:end]:
            if time.monotonic()>=deadline: return "unknown",None,"reconstruction time budget reached"
            states.append(states[-1]|((states[-1]<<w)&mask))
        for j in range(end-start-1,-1,-1):
            if not remaining: break
            if time.monotonic()>=deadline: return "unknown",None,"reconstruction time budget reached"
            if (states[j]>>remaining)&1: continue
            w,ids=packed[start+j]
            if remaining<w or not ((states[j]>>(remaining-w))&1):
                raise RuntimeError("DP reconstruction inconsistency")
            picked.extend(ids); remaining-=w
    if remaining: raise RuntimeError("DP reconstruction incomplete")
    return "sat",picked,f"{done:,} compressed DP transitions"

def symbolic_solve(t,groups,deadline,seed,verbose):
    """One exact bounded-integer variable per distinct weight."""
    items=sorted(groups.items(),reverse=True)
    try:
        import z3
    except ImportError:
        return symbolic_native(t,items,deadline,seed)
    solver=z3.SolverFor("QF_LIA")
    solver.set(random_seed=seed&0xffffffff)
    variables=[z3.Int(f"c{i}") for i in range(len(items))]
    for c,(w,ids) in zip(variables,items): solver.add(c>=0,c<=min(len(ids),t//w))
    solver.add(z3.Sum([w*c for c,(w,_) in zip(variables,items)])==t)
    remaining=int((deadline-time.monotonic())*1000)
    if remaining<=0: return "unknown",None,"symbolic construction exceeded budget"
    solver.set(timeout=max(1,remaining))
    status=solver.check()
    if status!=z3.sat: return str(status),None,solver.reason_unknown() if status==z3.unknown else "exact constraints inconsistent"
    model=solver.model()
    counts=[model.eval(c,model_completion=True).as_long() for c in variables]
    return decode_counts(t,items,counts)

def decode_counts(t,items,counts):
    if len(counts)!=len(items): raise RuntimeError("Missing symbolic variables")
    ids=[]; total=0
    for (w,indices),k in zip(items,counts):
        if not 0<=k<=len(indices): raise RuntimeError("Invalid multiplicity")
        ids.extend(indices[:k]); total+=w*k
    if total!=t: raise RuntimeError("Symbolic model failed exact verification")
    return "sat",ids,"exact integer constraint model"

def symbolic_native(t,items,deadline,seed):
    import ctypes,ctypes.util
    path=ctypes.util.find_library("z3")
    if not path: return "unknown",None,"install z3-solver for symbolic backend"
    z=ctypes.CDLL(path); ptr=ctypes.c_void_p; string=ctypes.c_char_p
    def declare(name,args,result):
        f=getattr(z,name); f.argtypes=args; f.restype=result; return f
    mkcfg=declare("Z3_mk_config",[],ptr); mkctx=declare("Z3_mk_context",[ptr],ptr)
    delcfg=declare("Z3_del_config",[ptr],None); delctx=declare("Z3_del_context",[ptr],None)
    evaluate=declare("Z3_eval_smtlib2_string",[ptr,string],string)
    lines=["(set-logic QF_LIA)",f"(set-option :smt.random_seed {seed&0xffffffff})"]
    terms=[]
    for i,(w,ids) in enumerate(items):
        lines.extend([f"(declare-fun c{i} () Int)",f"(assert (<= 0 c{i}))",f"(assert (<= c{i} {min(len(ids),t//w)}))"])
        terms.append(f"(* {w} c{i})")
    total=terms[0] if len(terms)==1 else f"(+ {' '.join(terms)})"
    lines.append(f"(assert (= {total} {t}))")
    remaining=int((deadline-time.monotonic())*1000)
    if remaining<=0: return "unknown",None,"symbolic construction exceeded budget"
    cfg=mkcfg(); ctx=mkctx(cfg); delcfg(cfg)
    try:
        def ev(s): return evaluate(ctx,s.encode()).decode().strip()
        result=ev(f"(set-option :timeout {remaining})\n"+"\n".join(lines)+"\n(check-sat)")
        if result=="unknown": return result,None,ev("(get-info :reason-unknown)")
        if result=="unsat": return result,None,"exact constraints inconsistent"
        if result!="sat": raise RuntimeError("Unexpected solver status: "+result)
        model=ev("(get-value ("+" ".join(f"c{i}" for i in range(len(items)))+"))")
        found={int(i):int(k) for i,k in re.findall(r"\(c(\d+)\s+(\d+)\)",model)}
        return decode_counts(t,items,[found[i] for i in range(len(items))])
    finally: delctx(ctx)

def solve(values,target,a,seed,verbose=True):
    start=time.monotonic(); deadline=start+a.timeout
    pre,reason=preprocess(values,target)
    picked=None; method="preprocessing"
    if pre is None:
        status="unsat"
    else:
        t,groups,invert,negatives,gcd=pre
        if verbose:
            print(f"Reduced target: {t} | unique eligible weights: {len(groups):,} | GCD: {gcd} | complement: {invert}",flush=True)
        if t==0: status,picked,reason="sat",[],"exact zero/complement target"
        elif time.monotonic()>=deadline: status,reason="unknown","preprocessing budget exhausted"
        else:
            # Greedy success is certified by the final exact sum; failure proves nothing.
            picked=greedy_solution(t,groups) if not a.no_greedy and a.method=="auto" else None
            if picked is not None: status,method,reason="sat","greedy certificate","feasible exact subset"
            else:
                packed=chunks(groups,t) if a.method!="symbolic" else []
                fits,block,memory=dp_capacity(t,len(packed),a.memory_mb,a.max_target)
                if a.method=="bitset" or (a.method=="auto" and fits):
                    method="compressed bitset DP"
                    if not fits:
                        status,picked,reason="unknown",None,"target or estimated DP memory exceeds configured cap"
                    else:
                        if verbose: print(f"DP compressed chunks: {len(packed):,} | checkpoint block: {block:,} | estimated state memory <= {memory/1024**2:.1f} MiB",flush=True)
                        status,picked,reason=bitset_solve(t,packed,block,deadline,verbose)
                else:
                    method="symbolic integer constraints"
                    if len(groups)>a.max_symbolic_groups:
                        status,picked,reason="unknown",None,"distinct-weight symbolic model exceeds configured group cap"
                    else:
                        status,picked,reason=symbolic_solve(t,groups,deadline,seed,verbose)
        if status=="sat": picked=restore(picked,values,invert,negatives)
    verified=False
    if status=="sat":
        verified=len(picked)==len(set(picked)) and all(0<=i<len(values) for i in picked) and sum(values[i] for i in picked)==target
        if not verified: raise RuntimeError("Exact subset certificate failed")
    return {"status":status,"method":method,"items":len(values),"target":str(target),
            "subset_size":len(picked) if picked is not None else None,
            "verified":verified,"seconds":time.monotonic()-start,"reason":reason,
            "selected_indices":picked,"selected_values":[str(values[i]) for i in picked] if picked is not None else None}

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
    b=copy(a); b.method="bitset"; b.no_greedy=True; b.timeout=10; b.max_target=1000000; b.memory_mb=128
    rng=random.Random(42)
    # Cross-check every target of small mixed-sign, duplicate-containing groups.
    values=[-7,3,3,9,0,-2,4]
    possible={0}
    for v in values: possible|={x+v for x in possible}
    for t in range(-12,23):
        r=solve(values,t,b,42,False)
        assert (r["status"]=="sat")== (t in possible)
        assert r["status"] in ("sat","unsat")
        if r["status"]=="sat": assert r["verified"]
    for _ in range(50):
        v=[rng.randrange(-15,16) for i in range(20)]
        t=sum(v[i] for i in rng.sample(range(20),8))
        r=solve(v,t,b,42,False); assert r["verified"]
    v=[rng.randrange(1,1024) for _ in range(100000)]
    t=sum(v[i] for i in rng.sample(range(len(v)),250))
    r=solve(v,t,b,42,False); assert r["verified"]
    print(f"PASS: signed values, duplicates, UNSAT cases, and 100,000-item bitset test in {r['seconds']:.4f}s")
    b.method="symbolic"; m=10**80
    r=solve([6*m+1,4*m+2,3*m+3,2*m+4],7*m+5,b,42,False)
    if r["status"]=="unknown" and "install" in r["reason"]:
        print("SKIP: symbolic backend not installed")
    else:
        assert r["verified"]; print("PASS: exact symbolic 81-digit integer coefficients")

def main():
    if hasattr(sys,"set_int_max_str_digits"): sys.set_int_max_str_digits(0)
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument("--input",help="JSON array/object or whitespace/comma-separated integers")
    source.add_argument("--values",help="Comma-separated exact integer values")
    p.add_argument("--target",type=int)
    p.add_argument("--items",type=int,default=100000)
    p.add_argument("--value-bits",type=int,default=10)
    p.add_argument("--pick",type=int,default=250,help="Generate a feasible demo target using this many hidden indices")
    p.add_argument("--method",choices=["auto","bitset","symbolic"],default="auto")
    p.add_argument("--no-greedy",action="store_true")
    p.add_argument("--timeout",type=float,default=60)
    p.add_argument("--memory-mb",type=int,default=256)
    p.add_argument("--max-target",type=int,default=20000000)
    p.add_argument("--max-symbolic-groups",type=int,default=10000)
    p.add_argument("--rows",type=int,default=256)
    p.add_argument("--cols",type=int,default=256)
    p.add_argument("--frames",type=int,default=30)
    p.add_argument("--camera",type=int)
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--height",type=int,default=720)
    p.add_argument("--stability",type=float,default=.18)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--headless",action="store_true")
    p.add_argument("--no-optics",action="store_true")
    p.add_argument("--output",default="subset_results.json")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if (min(a.rows,a.cols,a.frames,a.width,a.height,a.memory_mb,a.max_target,a.max_symbolic_groups,a.items,a.value_bits)<=0 or
        a.pick<0 or a.seed<0 or not math.isfinite(a.stability) or a.stability<=0 or
        not math.isfinite(a.timeout) or not 0<a.timeout<=2147483):
        p.error("Invalid parameters")
    if a.self_test: self_test(a); return
    try:
        values,default_target=read_values(a)
        target=a.target if a.target is not None else default_target
        if target is None: raise ValueError("Specify --target or include target in JSON")
    except (OSError,ValueError,KeyError) as e: p.error(str(e))
    seed=optical_seed(a)
    print(f"Subset problem | {len(values):,} indices | exact target {target} | method {a.method}",flush=True)
    result=solve(values,target,a,seed)
    with open(a.output,"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ("selected_indices","selected_values")},indent=2))
    print(f"Complete output: {a.output}",flush=True)
    if result["status"]=="unknown": raise SystemExit(2)
    if result["status"]=="unsat": raise SystemExit(3)

if __name__=="__main__": main()
