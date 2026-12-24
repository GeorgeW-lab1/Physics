#!/usr/bin/env python3
"""Cooperative Pentalateral Theory of Mind | George Wagenknecht concepts.

Synthetic research simulator, NOT a clinical tool. No real person, biometrics,
or identity records are used. "Neurosis" denotes a fictional latent distress
variable on [0,100], not a diagnosis or a validated biological measurement.

Install: py -m pip install numpy
GUI:     py pentalateral_neurosis_simulator.py
CLI:     py pentalateral_neurosis_simulator.py --headless --steps 1000 --csv results.csv
Test:    py pentalateral_neurosis_simulator.py --self-test
"""
import argparse
import csv
import itertools
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import numpy as np

NAMES = ("Autonomic proxy", "Endocrine proxy", "Neural proxy",
         "Motor proxy", "Behavioural proxy")
MODES = ("Complementary", "Redundant", "Independent null")
SUBSETS = tuple(s for k in range(1, 6) for s in itertools.combinations(range(5), k))
assert len(SUBSETS) == 31


@dataclass(frozen=True)
class Config:
    noise: float = 0.16
    window: int = 8
    mode: str = MODES[0]
    seed: int = 42


class Target:
    """Fictional target. Observations and ground truth are separate."""
    def __init__(self, seed, cfg):
        self.rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.state = float(self.rng.uniform(.2, .8))
        self.t = 0

    def advance(self, drive):
        # Stable stochastic state transition; drive is an abstract input.
        self.state = float(np.clip(.88*self.state + .12*drive
                                  + self.rng.normal(0, .045), 0, 1))
        self.t += 1
        return self.state

    def observe(self):
        r = self.rng
        noise = self.cfg.noise
        if self.cfg.mode == MODES[2]:
            return r.normal(.5, max(noise, .05), 5)
        if self.cfg.mode == MODES[1]:
            # Repeated evidence, not five independent sensors.
            shared = self.state + r.normal(0, noise)
            return np.full(5, shared)
        gain = np.array([1.0, .85, 1.15, .72, 1.04])
        bias = np.array([0., .08, -.06, .14, -.02])
        shared = r.normal(0, noise*.25)
        return bias + gain*self.state + shared + r.normal(0, noise, 5)


def chunk(window):
    """One agent's recency-weighted observation chunk."""
    a = np.asarray(window, dtype=float)
    w = np.exp(np.linspace(-2.0, 0, len(a)))
    return float(np.dot(a, w)/w.sum())


def features(c):
    """All nonempty subset interactions, centered to improve conditioning."""
    z = np.asarray(c) - .5
    return np.array([np.prod(z[list(s)]) for s in SUBSETS])


class Agents:
    def __init__(self, cfg, pool):
        self.windows = [deque(maxlen=cfg.window) for _ in NAMES]
        self.pool = pool

    def observe(self, x):
        for w, v in zip(self.windows, x):
            w.append(float(v))
        # Immutable snapshots; each agent receives its own channel only.
        return np.array(list(self.pool.map(chunk, map(tuple, self.windows))))


def data(cfg, seed, n, pool):
    """Independent synthetic trajectory for supervised calibration."""
    target = Target(seed, cfg)
    agents = Agents(cfg, pool)
    r = np.random.default_rng(seed + 700)
    x, y = [], []
    drive = .5
    c = agents.observe(target.observe())
    for t in range(n + cfg.window):
        now = target.state
        if t % 35 == 0:
            drive = float(r.uniform(.05, .95))
        nxt = target.advance(drive)
        if t >= cfg.window:
            x.append(c)
            y.append((now, nxt))
        c = agents.observe(target.observe())
    return np.array(x), np.array(y)


class Ridge:
    def fit(self, x, y):
        self.mean = np.mean(x, axis=0)
        self.scale = np.maximum(np.std(x, axis=0), .02)
        z = (x-self.mean)/self.scale
        z = np.column_stack([np.ones(len(z)), z])
        pen = np.eye(z.shape[1])*8.0
        pen[0, 0] = 0
        self.w = np.linalg.solve(z.T@z + pen, z.T@y)
        return self

    def predict(self, x):
        x = np.atleast_2d(x)
        z = np.column_stack([np.ones(len(x)), (x-self.mean)/self.scale])
        return np.clip(z@self.w, 0, 1)


class Model:
    def __init__(self, cfg, pool):
        x, y = data(cfg, cfg.seed+10000, 3600, pool)
        f = np.array([features(c) for c in x])
        self.fusion = Ridge().fit(f, y)
        self.single = [Ridge().fit(x[:, i:i+1], y) for i in range(5)]
        self.baseline = y.mean(axis=0)
        # Separate trajectory calibrates absolute residual quantiles.
        cx, cy = data(cfg, cfg.seed+20000, 1200, pool)
        cp = self.fusion.predict(np.array([features(c) for c in cx]))
        self.radius = np.quantile(abs(cp-cy), .9, axis=0)

    def infer(self, c):
        p = self.fusion.predict(features(c))[0]
        a = np.array([m.predict([[c[i]]])[0] for i, m in enumerate(self.single)])
        return p, a


class Simulation:
    def __init__(self, cfg):
        self.cfg = cfg
        self.pool = ThreadPoolExecutor(max_workers=5)
        self.model = Model(cfg, self.pool)
        self.agents = Agents(cfg, self.pool)
        self.target = Target(cfg.seed, cfg)
        self.pending = None
        self.history = deque(maxlen=400)
        self.n = 0
        self.sse = np.zeros(2)  # fusion current, prior forecast
        self.sae = np.zeros(2)
        self.base_sse = np.zeros(2)
        self.agent_sse = np.zeros(5)
        self.covered = 0
        self.forecasts = 0

    def close(self):
        self.pool.shutdown(wait=True)

    def step(self, drive):
        # Target evolves; any pending forecast was issued at previous step.
        actual = self.target.advance(drive)
        prev = self.pending
        c = self.agents.observe(self.target.observe())
        p, agents = self.model.infer(c)
        self.pending = float(p[1])
        lo = max(0., p[0]-self.model.radius[0])
        hi = min(1., p[0]+self.model.radius[0])
        # Exclude partial warm-up chunks from evaluation.
        valid = self.target.t >= self.cfg.window
        if valid:
            self.n += 1
            err = p[0]-actual
            self.sse[0] += err*err
            self.sae[0] += abs(err)
            self.base_sse[0] += (self.model.baseline[0]-actual)**2
            self.agent_sse += (agents[:,0]-actual)**2
            self.covered += int(lo <= actual <= hi)
            if prev is not None and self.target.t > self.cfg.window:
                self.forecasts += 1
                err = prev-actual
                self.sse[1] += err*err
                self.sae[1] += abs(err)
                self.base_sse[1] += (self.model.baseline[1]-actual)**2
        row = {"tick": self.target.t, "valid": int(valid), "drive": drive*100,
               "actual": actual*100, "implied": p[0]*100, "next_forecast": p[1]*100,
               "prior_forecast": "" if prev is None else prev*100,
               "lower": lo*100, "upper": hi*100, "absolute_error": abs(p[0]-actual)*100}
        for i in range(5):
            row[f"chunk_{i+1}"] = float(c[i])
            row[f"agent_{i+1}"] = float(agents[i,0]*100)
        self.history.append(row)
        return row

    def metrics(self):
        counts = np.array([self.n, self.forecasts])
        rmse = 100*np.sqrt(self.sse/np.maximum(counts, 1))
        mae = 100*self.sae/np.maximum(counts, 1)
        skill = [1-self.sse[i]/self.base_sse[i] if self.base_sse[i] > 1e-12 else float("nan")
                 for i in range(2)]
        return dict(n=self.n, forecasts=self.forecasts, rmse=rmse, mae=mae,
                    skill=skill, single=100*np.sqrt(self.agent_sse/max(self.n,1)),
                    coverage=100*self.covered/max(self.n,1))


def headless(cfg, steps, drive, path=None):
    sim = Simulation(cfg)
    fh = None
    try:
        if path:
            fh = open(path, "w", newline="", encoding="utf-8")
        writer = None
        for t in range(steps):
            # Vary the synthetic context in repeated blocks by default.
            d = float(np.clip(drive + .30*np.sin(t/65), 0, 1))
            row = sim.step(d)
            if fh:
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
        return sim.metrics()
    finally:
        if fh:
            fh.close()
        sim.close()


def report(cfg, m):
    print(f"Mode: {cfg.mode} | evaluated: {m['n']} | forecasts: {m['forecasts']}")
    print(f"Current estimate MAE: {m['mae'][0]:.2f} | RMSE: {m['rmse'][0]:.2f}")
    print(f"Next-step forecast MAE: {m['mae'][1]:.2f} | RMSE: {m['rmse'][1]:.2f}")
    print(f"MSE skill vs training-mean baseline: current={m['skill'][0]:+.3f}, next={m['skill'][1]:+.3f}")
    print("Individual agent RMSE:", ", ".join(f"{v:.2f}" for v in m["single"]))
    print(f"Empirical interval coverage: {m['coverage']:.1f}% (90% calibration target; not guaranteed)")
    print("All units are synthetic points, not clinical measurements.")


def gui(cfg):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    root = tk.Tk()
    root.title("CPTM | Five-agent synthetic distress laboratory")
    root.geometry("1040x750")
    root.minsize(880, 660)
    root.configure(bg="#eef3f6")
    outer = ttk.Frame(root, padding=14)
    outer.pack(fill="both", expand=True)
    ttk.Label(outer, text="Cooperative Pentalateral Simulator", font=("Segoe UI", 20, "bold")).pack(anchor="w")
    ttk.Label(outer, text="Fictional target • parallel observations • 31 subset interactions • no clinical interpretation").pack(anchor="w", pady=(0,10))

    controls = ttk.Frame(outer); controls.pack(fill="x")
    mode = tk.StringVar(value=cfg.mode)
    noise = tk.DoubleVar(value=cfg.noise)
    window = tk.IntVar(value=cfg.window)
    drive = tk.DoubleVar(value=.5)
    speed = tk.IntVar(value=80)
    for i,(label,var,values) in enumerate([("Evidence mode",mode,MODES),("Noise SD",noise,None),("Chunk window",window,None)]):
        ttk.Label(controls,text=label).grid(row=0,column=i,padx=5,sticky="w")
        if values:
            ttk.Combobox(controls,textvariable=var,values=values,state="readonly",width=22).grid(row=1,column=i,padx=5)
        else:
            ttk.Spinbox(controls,textvariable=var,from_=.01 if i==1 else 1,to=1 if i==1 else 64,increment=.02 if i==1 else 1,width=10).grid(row=1,column=i,padx=5)
    ttk.Label(controls,text="Synthetic stress input").grid(row=0,column=3,padx=5,sticky="w")
    ttk.Scale(controls,variable=drive,from_=0,to=1,length=160).grid(row=1,column=3,padx=5)
    ttk.Label(controls,text="Tick interval (ms)").grid(row=0,column=4,padx=5,sticky="w")
    ttk.Spinbox(controls,textvariable=speed,from_=10,to=1000,increment=10,width=9).grid(row=1,column=4,padx=5)
    actions=ttk.Frame(outer); actions.pack(fill="x",pady=8)
    state={"running":True,"sim":None,"rows":[],"timer":None}
    status=tk.StringVar(value="Calibrating synthetic agents...")
    ttk.Label(actions,textvariable=status).pack(side="right")
    cards=ttk.Frame(outer); cards.pack(fill="x",pady=4)
    vals=[]
    for i,label in enumerate(("Actual synthetic state","Implied state","Next-step forecast","90% calibrated interval")):
        block=ttk.LabelFrame(cards,text=label,padding=8);block.grid(row=0,column=i,sticky="ew",padx=4)
        cards.columnconfigure(i,weight=1)
        v=tk.StringVar(value="—"); vals.append(v)
        ttk.Label(block,textvariable=v,font=("Segoe UI",19,"bold")).pack()
    table=ttk.Treeview(outer,columns=("channel","chunk","estimate","rmse"),show="headings",height=5)
    for key,label,width in [("channel","Parallel agent",240),("chunk","Semantic chunk",160),("estimate","Implied state / 100",160),("rmse","Running RMSE",150)]:
        table.heading(key,text=label);table.column(key,width=width,anchor="w" if key=="channel" else "center")
    for i,name in enumerate(NAMES):table.insert("", "end",iid=str(i),values=(name,"—","—","—"))
    table.pack(fill="x",pady=8)
    canvas=tk.Canvas(outer,bg="#ffffff",highlightthickness=1,highlightbackground="#c2d3dc",height=220)
    canvas.pack(fill="both",expand=True)
    metrics=tk.StringVar(value="")
    ttk.Label(outer,textvariable=metrics,font=("Segoe UI",10)).pack(anchor="w",pady=8)
    ttk.Label(outer,text="Blue: simulated truth   •   Teal: cooperative estimate   •   Orange: previous forecast\nSynthetic ground truth is used only for offline calibration and evaluation. Negative skill means worse than baseline.",wraplength=970).pack(anchor="w")

    def draw():
        canvas.delete("all")
        w=max(canvas.winfo_width(),250); h=max(canvas.winfo_height(),150)
        l,r,top,bottom=45,w-15,12,h-24
        for v in (0,25,50,75,100):
            yy=bottom-(bottom-top)*v/100
            canvas.create_line(l,yy,r,yy,fill="#e5ebf0")
            canvas.create_text(l-7,yy,text=str(v),anchor="e",fill="#526578")
        hist=list(state["sim"].history)[-200:]
        for key,col in [("actual","#345aa3"),("implied","#008c82"),("prior_forecast","#d17925")]:
            pts=[]
            for i,row in enumerate(hist):
                if row[key]=="":
                    continue
                pts += [l+(r-l)*i/max(1,len(hist)-1),bottom-(bottom-top)*float(row[key])/100]
            if len(pts)>=4:canvas.create_line(*pts,fill=col,width=2)
        canvas.create_text(l,bottom+12,text=str(hist[0]["tick"]) if hist else "0",anchor="w",fill="#526578")
        if hist:canvas.create_text(r,bottom+12,text=str(hist[-1]["tick"]),anchor="e",fill="#526578")

    def tick():
        if state["running"] and state["sim"]:
            sim=state["sim"]
            row=sim.step(drive.get())
            state["rows"].append(row)
            for v,key in zip(vals[:3],("actual","implied","next_forecast")):v.set(f"{row[key]:.1f}")
            vals[3].set(f"{row['lower']:.1f}–{row['upper']:.1f}")
            m=sim.metrics()
            for i,name in enumerate(NAMES):
                table.item(str(i),values=(name,f"{row[f'chunk_{i+1}']:.4f}",f"{row[f'agent_{i+1}']:.2f}",f"{m['single'][i]:.2f}" if m["n"] else "—"))
            metrics.set(f"Validated ticks: {m['n']}  |  Current MAE: {m['mae'][0]:.2f}  |  Next MAE: {m['mae'][1]:.2f}  |  Skill: {m['skill'][0]:+.3f}  |  Coverage: {m['coverage']:.1f}%" if m["n"] else "Warming up temporal chunks...")
            draw()
            status.set(f"Tick {row['tick']} · {sim.cfg.mode}")
        try: delay=max(10,min(1000,speed.get()))
        except tk.TclError:delay=80
        state["timer"]=root.after(delay,tick)

    def reset():
        try:
            c=Config(float(noise.get()),int(window.get()),mode.get(),cfg.seed)
            if not 0<=c.noise<=1 or not 1<=c.window<=64:raise ValueError("Noise 0–1; window 1–64.")
        except (ValueError,tk.TclError) as ex:
            messagebox.showerror("Invalid configuration",str(ex));return
        status.set("Calibrating...");root.update_idletasks()
        new=Simulation(c)
        if state["sim"]:state["sim"].close()
        state["sim"]=new;state["rows"]=[];state["running"]=True
        status.set("Running");pause_btn.configure(text="Pause")
        draw()

    def toggle():
        state["running"]=not state["running"]
        pause_btn.configure(text="Pause" if state["running"] else "Resume")
        status.set("Running" if state["running"] else "Paused")

    def export():
        rows=state["rows"]
        if not rows:return
        path=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")])
        if path:
            try:
                with open(path,"w",newline="",encoding="utf-8") as f:
                    wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
                status.set("CSV exported")
            except OSError as ex:messagebox.showerror("Export failed",str(ex))

    pause_btn=ttk.Button(actions,text="Pause",command=toggle);pause_btn.pack(side="left",padx=4)
    ttk.Button(actions,text="Apply / Reset",command=reset).pack(side="left",padx=4)
    ttk.Button(actions,text="Export CSV",command=export).pack(side="left",padx=4)
    def close():
        if state["timer"] is not None:root.after_cancel(state["timer"])
        if state["sim"]:state["sim"].close()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    reset();tick();root.mainloop()


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--noise",type=float,default=.16)
    p.add_argument("--window",type=int,default=8)
    p.add_argument("--mode",choices=MODES,default=MODES[0])
    p.add_argument("--drive",type=float,default=.5)
    p.add_argument("--csv",type=Path)
    a=p.parse_args()
    if not 0<=a.noise<=1 or not 1<=a.window<=64 or not 0<=a.drive<=1 or a.steps<=a.window:
        p.error("noise/drive in [0,1], window in [1,64], steps > window")
    cfg=Config(a.noise,a.window,a.mode,a.seed)
    if a.self_test:
        for mode in MODES:
            c=Config(a.noise,a.window,mode,a.seed)
            m=headless(c,a.steps,a.drive)
            assert m["n"]==a.steps-a.window+1
            assert np.all(np.isfinite(m["rmse"]))
            assert m["forecasts"]==m["n"]-1
            report(c,m)
        print("SELF TEST PASSED")
    elif a.headless:report(cfg,headless(cfg,a.steps,a.drive,a.csv))
    else:gui(cfg)


if __name__=="__main__":
    main()
