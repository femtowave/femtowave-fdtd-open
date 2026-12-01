import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def rd(fs):
    rows=[]
    for f in fs:
        for l in open(f):
            p=l.split(); lam=float(p[0]); ms=[(float(p[i]),float(p[i+1][2:]),float(p[i+2][4:])) for i in range(1,len(p),3)]
            rows.append((lam,ms))
    return sorted(rows)
w50=rd(["w50.txt"]); w40=rd(["w40.txt"])
def series(rows, sel):
    out=[]
    for lam,ms in rows:
        v=[m[0] for m in ms if sel(m)]
        if v: out.append((lam,v[0]))
    return np.array(out)
te=lambda m: m[1]>0.5; tm=lambda m: m[1]<0.2
def te1(rows):
    out=[]
    for lam,ms in rows:
        t=[m[0] for m in ms if m[1]>0.5]
        if len(t)>1: out.append((lam,t[1]))
    return np.array(out)
INK,MUTED,GRID="#1f1f1f","#6b6b6b","#e6e6e6"; C1,C2="#2a78d6","#eb6834"
plt.rcParams.update({"font.size":10,"axes.edgecolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED,"axes.labelcolor":INK})
fig,ax=plt.subplots(figsize=(7.2,4.4),dpi=150)
for rows,c,lab in ((w50,C1,"0.50 µm"),(w40,C2,"0.40 µm")):
    a=series(rows,te); b=series(rows,tm)
    ax.plot(a[:,0],a[:,1],color=c,lw=2,marker="o",ms=5,label=f"{lab} quasi-TE0")
    ax.plot(b[:,0],b[:,1],color=c,lw=2,ls=(0,(4,2)),marker="s",ms=5,label=f"{lab} quasi-TM0")
t1=te1(w50); ax.plot(t1[:,0],t1[:,1],color=C1,lw=1.5,ls=":",marker="^",ms=6,label="0.50 µm quasi-TE1 (found only up to 1.50 µm)")
ax.axhline(1.444,color=MUTED,lw=1); ax.text(1.648,1.455,"silica, n = 1.444",ha="right",color=MUTED,fontsize=8.5)
ax.axvline(1.55,color=MUTED,lw=0.8,alpha=0.5)
ax.set_xlabel("wavelength (µm)"); ax.set_ylabel("effective index n_eff")
ax.grid(True,color=GRID,lw=0.8); ax.set_axisbelow(True)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.set_title("Example 3: guided modes from femtowave's mode solver (20 nm grid, 4.0 x 3.0 µm cross-section)",fontsize=9.5,loc="left",color=INK)
ax.legend(frameon=False,fontsize=8,ncol=1,loc="center left",bbox_to_anchor=(0.52,0.47))
fig.tight_layout(); fig.savefig("../figures/neff_dispersion.png")
a=series(w50,te); i=list(a[:,0]).index(1.55); j,k=list(a[:,0]).index(1.5),list(a[:,0]).index(1.6)
d=(a[k,1]-a[j,1])/(a[k,0]-a[j,0]); print("TE0 0.50 n(1.55)=%.6f dn/dlam=%.4f /um ng=%.4f"%(a[i,1],d,a[i,1]-1.55*d))
