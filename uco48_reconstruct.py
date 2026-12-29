"""Data-driven 3D electrical reconstruction, NOT individual atomic coordinates."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image
from uco48_relaxed import FIELDS, Frame

N=48
CH=[f"ch{i:02d}" for i in range(1,N+1)]
PAIRS=np.triu_indices(N,1)

def newdir(p):
    p=Path(p);p.mkdir(parents=True,exist_ok=False);return p

def read_scan(path):
    p=Path(path)
    if p.is_dir():p=p/"frames.csv"
    meta=p.parent/"metadata.json"
    source=json.loads(meta.read_text(encoding="utf-8")).get("source","UNVERIFIED") if meta.is_file() else "UNVERIFIED"
    with p.open(newline="",encoding="utf-8-sig") as f:
        r=csv.DictReader(f)
        if not set(CH)<=set(r.fieldnames or []):
            raise ValueError("CSV requires the 48 raw columns ch01 through ch48.")
        frames=[];times=[]
        for i,row in enumerate(r):
            x=[float(row[k]) for k in CH]
            if not np.all(np.isfinite(x)) or any(v<0 or v>1023 for v in x):
                raise ValueError(f"Invalid ADC values in row {i+2}; input retained unchanged.")
            frames.append(x)
            times.append(float(row.get("host_s",row.get("time_s",i))))
    if len(frames)<2:raise ValueError("At least two readings required for electrical correlation.")
    return source,np.asarray(frames),np.asarray(times),p

def correlation(y):
    """Euclidean standardized-series distances. Constant channels undefined."""
    centered=y-y.mean(axis=0)
    norms=np.linalg.norm(centered,axis=0)
    valid=norms>np.finfo(float).eps*max(1.,np.max(norms))
    corr=np.full((N,N),np.nan);dist=np.full((N,N),np.nan)
    if np.any(valid):
        z=centered[:,valid]/norms[valid]
        c=np.clip(z.T@z,-1,1);np.fill_diagonal(c,1.)
        corr[np.ix_(valid,valid)]=c
        d=np.sqrt(np.maximum(0,2*(1-c)));np.fill_diagonal(d,0.)
        dist[np.ix_(valid,valid)]=d
    return valid,corr,dist

def mds(dist,valid,dimensions=3):
    coords=np.full((N,dimensions),np.nan)
    if not np.any(valid):return coords,np.array([]),0
    d=dist[np.ix_(valid,valid)]
    n=len(d);j=np.eye(n)-np.ones((n,n))/n
    b=-.5*j@(d*d)@j;b=(b+b.T)/2
    eig,vec=np.linalg.eigh(b);order=np.argsort(eig)[::-1];eig=eig[order];vec=vec[:,order]
    tol=np.finfo(float).eps*max(1.,abs(eig[0]))*n*16
    rank=int(np.sum(eig>tol))
    k=min(dimensions,rank)
    x=np.zeros((n,dimensions))
    if k:x[:,:k]=vec[:,:k]*np.sqrt(eig[:k])
    coords[valid]=x
    return coords,eig,rank

def distances(coords):
    return np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1)
def stress(observed,predicted):
    a=observed[PAIRS];b=predicted[PAIRS];ok=np.isfinite(a)&np.isfinite(b)
    den=np.sum(a[ok]**2)
    return float(np.sqrt(np.sum((a[ok]-b[ok])**2)/den)) if den>0 else None
def pair_stats(a,b):
    aa=a[PAIRS];bb=b[PAIRS];ok=np.isfinite(aa)&np.isfinite(bb);aa=aa[ok];bb=bb[ok]
    r=float(np.corrcoef(aa,bb)[0,1]) if len(aa)>1 and np.std(aa)>0 and np.std(bb)>0 else None
    return dict(comparable_pairs=int(len(aa)),pair_distance_pearson=r,
                pair_distance_rmse=float(np.sqrt(np.mean((aa-bb)**2))) if len(aa) else None)
def edges(dist,valid,k):
    """Display-only nearest-neighbor edges; never physical chemical bonds."""
    out=set()
    for i in np.flatnonzero(valid):
        peers=[j for j in np.flatnonzero(valid) if i!=j]
        peers.sort(key=lambda j:(dist[i,j],j))
        for j in peers[:k]:out.add(tuple(sorted((int(i),int(j)))))
    return sorted(out)

def reconstruct(y):
    valid,corr,d=correlation(y);coords,eig,rank=mds(d,valid)
    positive=np.clip(eig,0,None);total=positive.sum()
    fit=stress(d,distances(coords))
    holdout=None
    if len(y)>=4:
        cut=len(y)//2
        v1,c1,d1=correlation(y[:cut]);v2,c2,d2=correlation(y[cut:])
        x1,_,rank1=mds(d1,v1)
        holdout=pair_stats(d1,d2)
        holdout.update(train_frames=cut,holdout_frames=len(y)-cut,
          train_rank=rank1,train_embedding_stress_on_train=stress(d1,distances(x1)),
          train_embedding_stress_on_holdout=stress(d2,distances(x1)))
    summary=dict(frames=len(y),active_channels=int(valid.sum()),constant_channels=[i+1 for i in range(N) if not valid[i]],
       electrical_distance_rank=rank,three_dimensional_inertia_fraction=float(positive[:3].sum()/total) if total>0 else None,
       three_dimensional_relative_stress=fit,split_half_repeatability=holdout,
       units="dimensionless electrical dissimilarity, not Å or nm",
       point_identity="one point per varying electrode channel, not one atom",
       orientation="arbitrary rotation, reflection and translation; not physical specimen axes",
       interpretation="Correlation geometry only. Neither atomic positions, bonds, chemical species, crystal lattice nor electron-hole pairs are identified.")
    return valid,corr,d,coords,eig,summary

def export_geometry(out,y,valid,corr,d,x,eig,report,k):
    np.savetxt(out/"electrical_correlation.csv",corr,delimiter=",",fmt="%.8g")
    np.savetxt(out/"electrical_pair_distances.csv",d,delimiter=",",fmt="%.8g")
    np.savetxt(out/"electrical_coordinate_eigenvalues.csv",eig,delimiter=",",fmt="%.8g")
    with (out/"reconstructed_channels.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["channel","x_dimensionless","y_dimensionless","z_dimensionless","mean_adc","std_adc","status"])
        for i in range(N):
            w.writerow([i+1,*([float(v) for v in x[i]] if valid[i] else ["","",""]),float(y[:,i].mean()),float(y[:,i].std()),"electrical_point" if valid[i] else "undefined_constant_channel"])
    es=edges(d,valid,k)
    with (out/"electrical_display_edges.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["channel_a","channel_b","correlation","electrical_distance","edge_type"])
        w.writerows([(i+1,j+1,corr[i,j],d[i,j],"visual_nearest_neighbor_not_bond") for i,j in es])
    shown=np.flatnonzero(valid);index={int(v):i for i,v in enumerate(shown)}
    # PLY point cloud with channel identity; explicitly not an atomic model format.
    with (out/"electrical_structure.ply").open("w",encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\ncomment Dimensionless electrical embedding of channels; not atoms\n")
        f.write(f"element vertex {len(shown)}\nproperty float x\nproperty float y\nproperty float z\nproperty int channel\n")
        f.write(f"element edge {len(es)}\nproperty int vertex1\nproperty int vertex2\nend_header\n")
        for i in shown:f.write(f"{x[i,0]:.8g} {x[i,1]:.8g} {x[i,2]:.8g} {i+1}\n")
        for i,j in es:f.write(f"{index[i]} {index[j]}\n")
    (out/"reconstruction_report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return es

def render(out,y,t,valid,corr,x,es,report,source,gif_frames):
    # Fixed 3D electrical geometry; orientation rotates and ADC colors change.
    shown=np.flatnonzero(valid)
    fig=plt.figure(figsize=(12,6.4),facecolor="#111a26")
    gs=fig.add_gridspec(2,3,width_ratios=[2.1,1.1,1.1],height_ratios=[1,1],
                       left=.05,right=.96,top=.85,bottom=.13,wspace=.3,hspace=.38)
    ax=fig.add_subplot(gs[:,0],projection="3d");ac=fig.add_subplot(gs[0,1:]);am=fig.add_subplot(gs[1,1]);av=fig.add_subplot(gs[1,2])
    for a in (ax,ac,am,av):a.set_facecolor("#1b2938")
    fig.suptitle("UCO48  |  ELECTRICAL STRUCTURE RECONSTRUCTION",fontsize=17,fontweight="bold",color="white",y=.965)
    fig.text(.5,.908,f"{source} — channel geometry only; atomic coordinates are not measured",ha="center",color="#ffd28b",fontsize=11)
    ax.set_title("3D correlation embedding · arbitrary units",color="white",fontsize=11)
    lim=max(1e-3,float(np.max(np.abs(x[valid])))*1.15) if len(shown) else 1
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim))
    ax.set_box_aspect([1,1,1]);ax.set_axis_off()
    for i,j in es:ax.plot(*x[[i,j]].T,color="#738596",alpha=.35,lw=.8)
    cm=plt.get_cmap("viridis")
    dots=ax.scatter(*x[shown].T,c=y[0,shown],cmap=cm,vmin=0,vmax=1023,s=48,edgecolor="#dce4eb",lw=.35,depthshade=False)
    for i in shown:ax.text(*x[i],str(i+1),color="#d9e4ea",fontsize=6)
    if not len(shown):ax.text2D(.5,.5,"All channels constant: no geometry",ha="center",transform=ax.transAxes,color="white")
    st=report["three_dimensional_relative_stress"]
    inertia=report["three_dimensional_inertia_fraction"]
    ax.text2D(.02,.035,
       f"Numerical rank {report['electrical_distance_rank']} | 3D inertia {inertia:.2%}" if inertia is not None else "No defined variation",
       color="#c4d5e2",fontsize=10,transform=ax.transAxes)
    ax.text2D(.02,.0,"3D stress "+(f"{st:.4g}" if st is not None else "undefined")+" | links are not bonds",color="#c4d5e2",fontsize=9,transform=ax.transAxes)
    masked=np.ma.masked_invalid(corr)
    cmap=plt.get_cmap("coolwarm").copy();cmap.set_bad("#52606b")
    im=ac.imshow(masked,cmap=cmap,vmin=-1,vmax=1,aspect="auto")
    ac.set_title("48 × 48 electrical correlation",color="white",fontsize=11)
    ac.set(xlabel="Channel index",ylabel="Channel index",xticks=[0,7,15,23,31,39,47],yticks=[0,7,15,23,31,39,47],xticklabels=[1,8,16,24,32,40,48],yticklabels=[1,8,16,24,32,40,48])
    cb=fig.colorbar(im,ax=ac,pad=.02);cb.ax.tick_params(colors="white",labelsize=8)
    adc=am.imshow(y[0].reshape(8,6),cmap="gray",vmin=0,vmax=1023)
    am.set_title("Raw ADC index map",color="white",fontsize=10)
    am.set(xticks=[],yticks=[])
    bars=av.bar(np.arange(1,49),y[0],width=.85,color=cm(y[0]/1023))
    av.set(xlim=(0,49),ylim=(0,1023),xlabel="Channel",ylabel="ADC")
    av.set_title("All 48 current readings",color="white",fontsize=10)
    for a in (ac,am,av):
        a.tick_params(colors="#d3dce4",labelsize=8);a.xaxis.label.set_color("white");a.yaxis.label.set_color("white")
    stamp=fig.text(.5,.055,"",ha="center",color="#e6eef4",fontsize=10)
    fig.text(.5,.025,"Each point is a channel, not an atom.  Gray correlation cells are undefined.",ha="center",color="#9eb4c6",fontsize=9)
    images=[]
    indices=np.unique(np.linspace(0,len(y)-1,min(gif_frames,len(y)),dtype=int))
    for n,j in enumerate(indices):
        ax.view_init(elev=23,azim=25+360*n/max(1,len(indices)))
        dots.set_array(y[j,shown]);adc.set_data(y[j].reshape(8,6))
        for b,v in zip(bars,y[j]):b.set_height(v);b.set_color(cm(v/1023))
        stamp.set_text(f"Recorded frame {j+1:,}/{len(y):,}  |  elapsed / recorded timestamp {t[j]:.2f}")
        fig.canvas.draw()
        img=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
        images.append(img.convert("P",palette=Image.Palette.ADAPTIVE,colors=128))
        if n==len(indices)-1:img.save(out/"electrical_structure_final.png")
    images[0].save(out/"electrical_structure.gif",save_all=True,append_images=images[1:],duration=130,loop=0,disposal=2)
    plt.close(fig)

def analyze(path,out,k=2,gif_frames=40):
    source,y,t,p=read_scan(path)
    valid,corr,d,x,eig,report=reconstruct(y)
    report.update(source=source,input_csv=str(p),display_neighbors=k,rendered_gif_sampled=True)
    es=export_geometry(out,y,valid,corr,d,x,eig,report,k)
    render(out,y,t,valid,corr,x,es,report,source,gif_frames)
    print(f"{source}: {report['active_channels']} varying channels; electrical dimension {report['electrical_distance_rank']}; 3D stress {report['three_dimensional_relative_stress']}")
    print("Atomic structure: not established.")
    print("GIF:",out/"electrical_structure.gif")
    return report

def demo(out):
    # Synthetic three latent drive components, not a lattice or an atomic simulator.
    rng=np.random.default_rng(2026)
    directions=rng.normal(size=(N,3));directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    t=np.arange(480)/28
    v=np.column_stack([np.sin(2*np.pi*t*.87),np.cos(2*np.pi*t*1.21),np.sin(2*np.pi*t*1.71+.6)])
    y=np.rint(500+95*(v@directions.T)+rng.normal(0,1.0,(len(t),N))).astype(int)
    scan=out/"simulated_scan";scan.mkdir()
    with (scan/"frames.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(FIELDS)
        for j,row in enumerate(y):w.writerow(Frame(j+1,0,j,round(t[j]*1000),0,0,float(t[j]),0,tuple(row)).row())
    (scan/"metadata.json").write_text(json.dumps(dict(source="SIMULATED",description="Three synthetic independent time-varying drives; random direction weights, no atoms or imposed lattice."),indent=2))
    return scan

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    for name in ("demo","reconstruct","capture"):
        s=sub.add_parser(name)
        s.add_argument("--out",required=True);s.add_argument("--neighbors",type=int,default=2)
        s.add_argument("--gif-frames",type=int,default=40)
        if name=="reconstruct":s.add_argument("--scan",required=True)
        if name=="capture":s.add_argument("--port",default="COM6");s.add_argument("--duration",type=float,default=60)
    a=p.parse_args()
    if not 0<=a.neighbors<=47 or not 1<=a.gif_frames<=160:p.error("Invalid display settings.")
    out=newdir(a.out)
    if a.mode=="demo":path=demo(out)
    elif a.mode=="capture":
        path=out/"capture"
        cmd=[sys.executable,str(Path(__file__).with_name("uco48_relaxed.py")),"--port",a.port,"--duration",str(a.duration),"--out",str(path)]
        proc=subprocess.Popen(cmd)
        try:rc=proc.wait()
        except KeyboardInterrupt:rc=proc.wait()
        if rc:raise SystemExit(rc)
    else:path=a.scan
    analyze(path,out,a.neighbors,a.gif_frames)

if __name__=="__main__":main()
