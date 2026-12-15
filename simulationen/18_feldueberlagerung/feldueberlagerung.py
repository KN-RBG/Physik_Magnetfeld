"""Überlagerung magnetischer Felder, Python 3 / NumPy / Matplotlib.
Ebene xy: lange Leiter senkrecht zur Ebene, idealisierte Punktdipole
mit Moment in der Ebene, homogenes Hintergrundfeld.
--test: Modelltests. Quellen sind idealisiert; Nahbereich ausgeblendet.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter
from dataclasses import dataclass

MU0=4*np.pi*1e-7
CORE=.012
COLORS=["#2475bd","#ce8030","#8853ad"]
GREEN="#268953"
@dataclass
class Source:
    kind:str
    x:float
    y:float
    strength:float
    angle:float=0.
    active:bool=True

def de(v,n=2):
    if not np.isfinite(v):return "–"
    return f"{v:.{n}f}".rstrip("0").rstrip(".").replace(".",",") if n else f"{v:.0f}"

def field(s,x,y):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    if not s.active:return np.zeros_like(x),np.zeros_like(y)
    a=np.deg2rad(s.angle)
    if s.kind=="Homogen":
        return np.full_like(x,s.strength*1e-3*np.cos(a)),np.full_like(y,s.strength*1e-3*np.sin(a))
    dx=x-s.x;dy=y-s.y;r2=dx*dx+dy*dy
    safe=np.where(r2>=CORE**2,r2,np.nan)
    if s.kind=="Leiter":
        k=MU0*s.strength/(2*np.pi*safe)
        return -k*dy,k*dx
    mx=s.strength*np.cos(a);my=s.strength*np.sin(a)
    k=MU0/(4*np.pi*safe**1.5)
    dot=mx*dx+my*dy
    return k*(3*dx*dot/safe-mx),k*(3*dy*dot/safe-my)

def total(sources,x,y):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    bx=np.zeros_like(x);by=np.zeros_like(y)
    for s in sources:
        u,v=field(s,x,y);bx+=u;by+=v
    return bx,by

def tests():
    s=Source("Leiter",0,0,10)
    assert np.allclose(field(s,.1,0),(0,2e-5),atol=1e-14)
    assert np.allclose(field(s,0,.1),(-2e-5,0),atol=1e-14)
    assert np.allclose(field(Source("Leiter",0,0,-10),.1,0),(0,-2e-5),atol=1e-14)
    assert np.isnan(field(s,0,0)[0])
    assert np.allclose(total([Source("Leiter",-.1,0,10),Source("Leiter",.1,0,10)],0,0),(0,0),atol=1e-14)
    assert np.allclose(total([Source("Leiter",-.1,0,10),Source("Leiter",.1,0,-10)],0,0),(0,4e-5),atol=1e-14)
    assert np.allclose(field(Source("Dipol",0,0,1),.1,0),(2e-4,0),atol=1e-14)
    assert np.allclose(field(Source("Dipol",0,0,1),0,.1),(-1e-4,0),atol=1e-14)
    assert np.allclose(field(Source("Dipol",0,0,1,90),0,.1),(0,2e-4),atol=1e-14)
    assert np.allclose(field(Source("Homogen",0,0,.1,90),.2,.3),(0,1e-4),atol=1e-14)
    assert np.allclose(field(Source("Leiter",0,0,10,active=False),0,0),(0,0))
    x=np.array([.1,.2]);y=np.zeros(2)
    assert np.allclose(field(s,x,y)[1],[2e-5,1e-5],atol=1e-14)
    print("12 Modelltests bestanden")

PRESETS={
"Gleichgerichtete Ströme":lambda:[Source("Leiter",-.08,0,10),Source("Leiter",.08,0,10),Source("Homogen",0,0,.025,90,False)],
"Gegenläufige Ströme":lambda:[Source("Leiter",-.08,0,10),Source("Leiter",.08,0,-10),Source("Homogen",0,0,.025,90,False)],
"Zwei Dipole":lambda:[Source("Dipol",-.08,0,.5,0),Source("Dipol",.08,0,.5,180),Source("Homogen",0,0,.025,90,False)],
"Leiter + homogenes Feld":lambda:[Source("Leiter",0,0,10),Source("Homogen",0,0,.025,90),Source("Dipol",.1,0,.5,0,False)],
"Freier Versuch":lambda:[Source("Leiter",-.08,0,10,active=False),Source("Dipol",.08,0,.5,active=False),Source("Homogen",0,0,.025,90,False)]}
SPECS={"Leiter":(-20,20,.1,"Stromstärke "+r"$I$ / A"),"Dipol":(0,2,.01,r"Moment $m_\mathrm{mag}$ / (A·m$^2$)"),"Homogen":(0,.5,.001,r"$B_0$ / mT")}
class GermanSlider(Slider):
    def _format(self,value):return de(value,3)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Überlagerung magnetischer Felder",fontsize=17,y=.98)
    ax=fig.add_axes([.055,.34,.48,.56])
    vec=fig.add_axes([.64,.51,.31,.36])
    read=fig.text(.60,.46,"",fontsize=10,va="top",linespacing=1.35)
    note=fig.text(.045,.018,"Messsonde oder Quelle mit der Maus verschieben. Homogenes Feld ist ortsunabhängig.",fontsize=9)
    fig.text(.045,.27,"Versuchsanordnung",weight="bold")
    preset=RadioButtons(fig.add_axes([.045,.075,.22,.18]),list(PRESETS))
    fig.text(.30,.27,"Quelle auswählen",weight="bold")
    choice=RadioButtons(fig.add_axes([.30,.16,.09,.095]),["1","2","3"])
    kind=RadioButtons(fig.add_axes([.40,.13,.14,.125]),["Leiter","Dipol","Homogen"])
    active=CheckButtons(fig.add_axes([.30,.10,.09,.05]),["Aktiv"],[True])
    fig.text(.57,.27,"Quellenparameter",weight="bold")
    sx=GermanSlider(fig.add_axes([.68,.22,.21,.019]),"", -18,18,valinit=-8)
    sy=GermanSlider(fig.add_axes([.68,.18,.21,.019]),"", -18,18,valinit=0)
    strength=GermanSlider(fig.add_axes([.68,.14,.21,.019]),"", -20,20,valinit=10)
    angle=GermanSlider(fig.add_axes([.68,.10,.21,.019]),"",0,360,valinit=0,valstep=5)
    fig.text(.57,.23,r"$x$ / cm",fontsize=9);fig.text(.57,.19,r"$y$ / cm",fontsize=9)
    slabel=fig.text(.57,.15,"",fontsize=9);fig.text(.57,.11,r"$\alpha$ / °",fontsize=9)
    checks=CheckButtons(fig.add_axes([.57,.045,.36,.04]),["Einzelfelder an der Sonde","Gesamtfeld-Pfeile"],[True,True])
    reset=Button(fig.add_axes([.30,.045,.20,.035]),"Sonde in die Mitte")
    state=dict(sources=PRESETS["Gleichgerichtete Ströme"](),probe=np.array([0.,0.]),busy=False,drag=None,grid=None)
    X,Y=np.meshgrid(np.linspace(-.20,.20,21),np.linspace(-.20,.20,21))
    def selected():return int(choice.value_selected)-1
    def load(_=None):
        state["busy"]=True
        s=state["sources"][selected()]
        kind.set_active(["Leiter","Dipol","Homogen"].index(s.kind))
        if active.get_status()[0]!=s.active:active.set_active(0)
        lo,hi,step,label=SPECS[s.kind]
        strength.valmin=lo;strength.valmax=hi;strength.valstep=step;strength.ax.set_xlim(lo,hi);slabel.set_text(label)
        sx.set_val(s.x*100);sy.set_val(s.y*100);strength.set_val(s.strength);angle.set_val(s.angle)
        sx.set_active(s.kind!="Homogen");sy.set_active(s.kind!="Homogen");angle.set_active(s.kind!="Leiter")
        state["busy"]=False;draw()
    def change(_=None):
        if state["busy"]:return
        s=state["sources"][selected()]
        s.x=sx.val/100;s.y=sy.val/100;s.strength=strength.val;s.angle=angle.val;s.active=active.get_status()[0]
        state["grid"]=None;draw()
    def change_kind(name):
        if state["busy"]:return
        s=state["sources"][selected()];s.kind=name;s.strength={"Leiter":10,"Dipol":.5,"Homogen":.025}[name]
        state["grid"]=None;load()
    def set_preset(name):
        state["sources"]=PRESETS[name]();state["grid"]=None;state["drag"]=None;load()
    def draw(_=None):
        if state["busy"]:return
        src=state["sources"];p=state["probe"]
        if state["grid"] is None:state["grid"]=total(src,X,Y)
        bx,by=state["grid"];mag=np.hypot(bx,by)
        ax.clear();ax.set(xlim=(-20,20),ylim=(-20,20),aspect="equal",xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        ax.set_title("Gesamtfeld – Pfeilrichtung und relative Feldstärke")
        ax.grid(alpha=.14)
        # Direction and compressed length; color indicates magnitude on a log scale.
        if checks.get_status()[1]:
            scale=1e-5
            size=np.where(mag>0,np.log1p(mag/scale),0)
            size=np.minimum(size,4)
            safe=np.where(mag>0,mag,1)
            ax.quiver(X*100,Y*100,bx/safe*size,by/safe*size,np.log10(np.maximum(mag,1e-10)),
                      cmap="viridis",angles="xy",scale_units="xy",scale=2.8,pivot="mid",width=.003,
                      clim=(-7,-2))
        for i,s in enumerate(src):
            if not s.active or s.kind=="Homogen":continue
            c=COLORS[i];x=s.x*100;y=s.y*100
            ax.add_patch(Circle((x,y),CORE*100,facecolor="white",edgecolor=c,lw=2 if i==selected() else 1.2,zorder=5))
            if s.kind=="Leiter":ax.text(x,y,"⊙" if s.strength>0 else "⊗" if s.strength<0 else "0",color=c,ha="center",va="center",fontsize=14,zorder=6)
            else:
                a=np.deg2rad(s.angle)
                ax.annotate("",xy=(x+1.5*np.cos(a),y+1.5*np.sin(a)),xytext=(x-1.5*np.cos(a),y-1.5*np.sin(a)),arrowprops=dict(arrowstyle="->",color=c,lw=2),zorder=6)
            ax.text(x,y+1.7,str(i+1),color=c,ha="center",weight="bold",zorder=7)
        ax.scatter(*(p*100),marker="+",s=150,color=GREEN,lw=2.5,zorder=10)
        values=np.array([field(s,*p) for s in src])*1000
        result=values.sum(axis=0)
        vec.clear();vec.set_aspect("equal");vec.grid(alpha=.2)
        vec.set_title("Vektoraddition an der Messsonde")
        vec.set(xlabel=r"$B_x$ / mT",ylabel=r"$B_y$ / mT")
        if np.all(np.isfinite(values)):
            chain=np.vstack(([0.,0.],np.cumsum(values,axis=0)))
            extent=max(.00001,np.max(np.abs(chain)),np.max(np.abs(values)))*1.3
            vec.set(xlim=(-extent,extent),ylim=(-extent,extent))
            if checks.get_status()[0]:
                for i,s in enumerate(src):
                    if s.active and np.linalg.norm(values[i])>0:
                        vec.annotate("",xy=chain[i+1],xytext=chain[i],arrowprops=dict(arrowstyle="->",color=COLORS[i],lw=2))
                        vec.text(*(chain[i]+values[i]/2),str(i+1),color=COLORS[i],fontsize=10)
            if np.linalg.norm(result)>1e-12:
                vec.annotate("",xy=result,xytext=(0,0),arrowprops=dict(arrowstyle="->",color=GREEN,lw=2.6))
            else:vec.scatter(0,0,color=GREEN,s=35)
            lines=[r"$B_{}$".format(i+1)+" = "+de(np.linalg.norm(v),5)+" mT" for i,v in enumerate(values) if src[i].active]
            lines+= [r"$B_{\mathrm{ges},x}$ = "+de(result[0],5)+" mT   |   "+r"$B_{\mathrm{ges},y}$ = "+de(result[1],5)+" mT",
                     r"$|\vec B_\mathrm{ges}|$ = "+de(np.linalg.norm(result),5)+" mT"]
            if np.linalg.norm(result)<1e-9:lines.append("Feldaufhebung an der Sonde.")
            read.set_text("\n".join(lines))
        else:
            vec.set(xlim=(-1,1),ylim=(-1,1));vec.text(0,0,"Nahbereich einer idealisierten Quelle",ha="center",wrap=True)
            read.set_text("Sonde außerhalb des ausgeblendeten Nahbereichs platzieren.")
        for a in (ax,vec):
            for axis in (a.xaxis,a.yaxis):axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,5)))
        fig.canvas.draw_idle()
    def press(event):
        if event.inaxes!=ax or event.button!=1 or event.xdata is None:return
        p=np.array([event.xdata,event.ydata])/100
        if np.linalg.norm(p-state["probe"])<.018:
            state["drag"]=("probe",None,np.zeros(2))
            return
        candidates=[(np.linalg.norm(p-[s.x,s.y]),i) for i,s in enumerate(state["sources"]) if s.active and s.kind!="Homogen"]
        if candidates and min(candidates)[0]<.025:
            _,i=min(candidates);choice.set_active(i);s=state["sources"][i]
            state["drag"]=("source",i,np.array([s.x,s.y])-p)
        else:
            state["probe"]=p;state["drag"]=("probe",None,np.zeros(2));draw()
    def motion(event):
        if state["drag"] is None or event.inaxes!=ax or event.xdata is None:return
        name,i,offset=state["drag"];p=np.array([event.xdata,event.ydata])/100
        if name=="probe":state["probe"]=np.clip(p,-.20,.20);draw()
        else:
            s=state["sources"][i];s.x,s.y=np.clip(p+offset,-.18,.18)
            state["grid"]=None;load()
    def release(_):state["drag"]=None
    def center(_):state["probe"]=np.zeros(2);draw()
    preset.on_clicked(set_preset);choice.on_clicked(load);kind.on_clicked(change_kind);active.on_clicked(change)
    for s in [sx,sy,strength,angle]:s.on_changed(change)
    checks.on_clicked(draw);reset.on_clicked(center)
    fig.canvas.mpl_connect("button_press_event",press);fig.canvas.mpl_connect("motion_notify_event",motion);fig.canvas.mpl_connect("button_release_event",release)
    load();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
