"""Hysterese und Weiß'sche Bezirke – Kursstufe.
numpy, matplotlib; python hysterese.py --test.
Didaktisches Ensemble bistabiler magnetischer Bezirke, keine reale Mikrostruktur.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import ListedColormap

MU0=4*np.pi*1e-7
HMAX=1200.
HSOFT=500.
def field_limit(hard):return HMAX if hard else HSOFT
MS=8e5
COUNT=240
def de(v,k=3):
    if abs(v)<.5*10**(-k):v=0
    return f"{v:.{k}f}".rstrip("0").rstrip(".").replace(".",",")
class GermanSlider(Slider):
    def _format(self,val):return de(val)
class Material:
    def __init__(self,hard=False):
        rng=np.random.default_rng(42)
        c=rng.uniform(.25,1.75,COUNT//2)*(360 if hard else 65)
        # Symmetric pairs of bias thresholds, with |bias| < coercivity.
        bias=rng.uniform(-.7,.7,COUNT//4)
        b=np.ravel(np.column_stack((bias,-bias)))*c
        self.up=np.repeat(b+c,2)
        self.down=np.repeat(b-c,2)
        self.s=np.tile([-1,1],COUNT//2)
        self.H=0.
    def step(self,H):
        self.H=float(H)
        self.s[H>=self.up]=1
        self.s[H<=self.down]=-1
        return self.M,self.B
    @property
    def M(self):return MS*np.mean(self.s)
    @property
    def B(self):return MU0*(self.H+self.M)
    @staticmethod
    def demagnetize_path(limit=HSOFT):
        return np.r_[np.array([(-1)**k*limit*(1-k/100) for k in range(100)]),0.]
def test():
    m=Material()
    assert field_limit(False)==500 and field_limit(True)==1200
    assert m.M==0
    assert np.isclose(m.step(HSOFT)[0],MS)
    assert m.step(0)[0]>0
    assert np.isclose(m.step(-HSOFT)[0],-MS)
    assert m.step(0)[0]<0
    assert np.isclose(m.B,MU0*m.M)
    for hard in [False,True]:
        m=Material(hard);m.step(field_limit(hard))
        for h in m.demagnetize_path(field_limit(hard)):m.step(h)
        assert abs(m.M)<.25*MS
    a,b=Material(),Material(True)
    a.step(HMAX);b.step(HMAX)
    a.step(-120);b.step(-120)
    assert b.M>a.M
    print("10 Modelltests bestanden")

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Hysterese und Weiß'sche Bezirke – Kursstufe",fontsize=18,y=.98)
    ax=fig.add_axes([.055,.46,.39,.37])
    graph=fig.add_axes([.53,.46,.43,.37])
    status=fig.text(.055,.91,"",fontsize=12,weight="bold")
    note=fig.text(.055,.365,"",fontsize=10)
    fig.text(.055,.32,"Material / Darstellung",weight="bold")
    materials=RadioButtons(fig.add_axes([.055,.215,.25,.085]),["Magnetisch weich","Magnetisch hart"])
    checks=CheckButtons(fig.add_axes([.055,.085,.25,.11]),["Äußere Feldstärke $H$","Magnetisierung $M$","Neukurve / Grenzkurve"],[True,True,True])
    fig.text(.36,.32,"Äußere magnetische Feldstärke $H$",weight="bold")
    slider=GermanSlider(fig.add_axes([.36,.258,.36,.035]),"", -HSOFT,HSOFT,valinit=0,valstep=5)
    fig.text(.36,.21,"$H$ / (A/m)   ·   Magnetische Anregung durch Strom",fontsize=10)
    fig.text(.36,.185,"$M$: magnetisches Dipolmoment pro Volumen",fontsize=10)
    fig.text(.77,.32,"Diagramm / Experimente",weight="bold")
    plots=RadioButtons(fig.add_axes([.77,.225,.19,.075]),["$B$-$H$-Diagramm","$M$-$H$-Diagramm"])
    cycle=Button(fig.add_axes([.36,.135,.17,.046]),"Hysterese durchlaufen")
    demag=Button(fig.add_axes([.55,.135,.17,.046]),"Entmagnetisieren")
    pause=Button(fig.add_axes([.36,.072,.17,.046]),"Pause")
    reset=Button(fig.add_axes([.55,.072,.17,.046]),"Zurücksetzen")
    clear=Button(fig.add_axes([.77,.135,.19,.046]),"Messkurve löschen")
    fig.text(.055,.025,"Modell: bistabile Bezirke mit verteilten Schaltschwellen; keine realen Domänenwände oder materialspezifischen Kennwerte.",fontsize=10)
    state={"model":Material(),"history":[(0.,0.,0.)],"queue":[],"busy":False,"paused":False}
    order=np.random.default_rng(8).permutation(COUNT)
    xx,yy=np.meshgrid(np.arange(20)+.5,np.arange(12)+.5)
    x,y=xx.ravel(),yy.ravel()
    def reference(hard):
        m=Material(hard)
        limit=field_limit(hard)
        virgin=np.array([(h,*m.step(h)) for h in np.linspace(0,limit,241)])
        loop=np.array([(h,*m.step(h)) for h in np.r_[np.linspace(limit,-limit,481),np.linspace(-limit,limit,481)]])
        down=loop[:481]
        idx=np.where((down[:-1,2]>=0)&(down[1:,2]<0))[0]
        hc=abs(np.interp(0,down[idx[0]:idx[0]+2,2][::-1],down[idx[0]:idx[0]+2,0][::-1])) if len(idx) else 0
        mr=np.interp(0,down[:,0][::-1],down[:,1][::-1])
        return virgin,loop,hc,MU0*mr
    refs={False:reference(False),True:reference(True)}
    def draw():
        m=state["model"];H=m.H;M=m.M;B=m.B
        hard=materials.value_selected.endswith("hart")
        h_on,m_on,ref_on=checks.get_status()
        ax.clear()
        ax.set(xlim=(0,20),ylim=(-2,14),aspect="equal")
        ax.axis("off")
        signs=m.s[order]
        ax.imshow((signs>0).reshape(12,20),extent=(0,20,0,12),origin="lower",cmap=ListedColormap(["#efb0a7","#a8c9ef"]),vmin=0,vmax=1,interpolation="nearest")
        for j in range(21):ax.plot([j,j],[0,12],color="white",lw=.5)
        for j in range(13):ax.plot([0,20],[j,j],color="white",lw=.5)
        ax.quiver(x,y,signs,np.zeros(COUNT),angles="xy",scale_units="xy",scale=1.65,pivot="mid",color="#23364a",width=.003,headwidth=4,headlength=4)
        def vector(value,scale,y,color,label):
            if abs(value)>1e-12:
                length=8*value/scale
                ax.annotate("",xy=(10+length,y),xytext=(10,y),arrowprops=dict(arrowstyle="-|>",lw=2.7,color=color))
            ax.text(.2,y,label,color=color,va="center",fontsize=11)
        if h_on:vector(H,field_limit(hard),13,"#245d9b","$H$")
        if m_on:vector(M,MS,-1,"#23834a","$M$")
        ax.set_title("Schematische magnetische Bezirke",fontsize=12)
        graph.clear()
        p=1 if plots.value_selected.startswith("$M$") else 2
        scale=1000 if p==1 else 1
        virgin,loop,hc,br=refs[hard]
        if ref_on:
            graph.plot(virgin[:,0],virgin[:,p]/scale,":",color="#7f8792",label="Neukurve")
            graph.plot(loop[:,0],loop[:,p]/scale,"--",color="#9ba5b2",label="Grenzkurve")
        hist=np.asarray(state["history"])
        graph.plot(hist[:,0],hist[:,p]/scale,color="#245d9b",lw=2,label="Aktueller Verlauf")
        graph.plot(H,(M if p==1 else B)/scale,"o",color="#c93636",ms=7)
        graph.axhline(0,color="#777",lw=.8);graph.axvline(0,color="#777",lw=.8)
        ymax=MS*1.15/1000 if p==1 else MU0*(MS+HMAX)*1.15
        limit=field_limit(hard)
        graph.set(xlim=(-limit,limit),ylim=(-ymax,ymax),xlabel="$H$ / (A/m)",ylabel="$M$ / (kA/m)" if p==1 else "$B$ / T")
        graph.grid(alpha=.22);graph.legend(fontsize=9,loc="lower right")
        for axis in (graph.xaxis,graph.yaxis):axis.set_major_formatter(FuncFormatter(lambda v,pos:de(v,2)))
        status.set_text("$H$ = "+de(H)+" A/m     |     $M$ = "+de(M/1000,1)+" kA/m     |     $B$ = "+de(B)+" T     |     Ausrichtung: "+de(100*np.mean(m.s>0),1)+" % nach rechts")
        note.set_text("Grenzkurve des Modells: Remanenz $B_{\\mathrm{r}}$ = "+de(br)+" T   ·   Koerzitivfeldstärke $H_{\\mathrm{c},B}$ ≈ "+de(hc,1)+" A/m")
        fig.canvas.draw_idle()
    def append(H):
        m=state["model"]
        M,B=m.step(H)
        state["history"].append((H,M,B))
        if len(state["history"])>15000:state["history"]=state["history"][-15000:]
    def set_H(H):
        state["busy"]=True;slider.set_val(H);state["busy"]=False
        append(float(H))
    def manual(H):
        if state["busy"]:return
        state["queue"]=[];append(float(H));draw()
    def start_path(points):
        state["queue"]=list(points);state["paused"]=False;pause.label.set_text("Pause")
    def cycle_run(_):
        H=state["model"].H
        limit=field_limit(materials.value_selected.endswith("hart"))
        start_path(np.r_[np.linspace(H,limit,61),np.linspace(limit,-limit,121),np.linspace(-limit,limit,121),np.linspace(limit,0,61)])
    def demag_run(_):
        H=state["model"].H
        # Quasistatic extremum sequence; interpolate each reversal for a continuous trace.
        points=[];old=H
        for target in Material.demagnetize_path(field_limit(materials.value_selected.endswith("hart"))):
            points.extend(np.linspace(old,target,5)[1:]);old=target
        start_path(points)
    def tick():
        if state["queue"] and not state["paused"]:
            set_H(state["queue"].pop(0));draw()
    def toggle(_):
        state["paused"]=not state["paused"]
        pause.label.set_text("Start" if state["paused"] else "Pause")
        fig.canvas.draw_idle()
    def restore(_=None):
        state.update(model=Material(materials.value_selected.endswith("hart")),history=[(0.,0.,0.)],queue=[],paused=False)
        state["busy"]=True
        limit=field_limit(materials.value_selected.endswith("hart"))
        slider.valmin=-limit;slider.valmax=limit
        slider.ax.set_xlim(-limit,limit)
        slider.set_val(0)
        state["busy"]=False
        pause.label.set_text("Pause");draw()
    def clear_history(_):
        m=state["model"];state["history"]=[(m.H,m.M,m.B)];draw()
    materials.on_clicked(restore);slider.on_changed(manual)
    checks.on_clicked(lambda _:draw());plots.on_clicked(lambda _:draw())
    cycle.on_clicked(cycle_run);demag.on_clicked(demag_run)
    pause.on_clicked(toggle);reset.on_clicked(restore);clear.on_clicked(clear_history)
    timer=fig.canvas.new_timer(interval=45);timer.add_callback(tick);timer.start()
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
