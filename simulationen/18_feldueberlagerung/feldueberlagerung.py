"""Überlagerung magnetischer Felder, Python 3 / NumPy / Matplotlib.
Ebene xy: lange Leiter senkrecht zur Ebene, Stabmagnete als
Ersatzpolmodell außerhalb des Magnetkörpers, homogenes Hintergrundfeld.
--test: Modelltests. Quellen sind idealisiert; Nahbereich ausgeblendet.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.transforms import Affine2D
from matplotlib.ticker import FuncFormatter
from dataclasses import dataclass

MU0=4*np.pi*1e-7
CORE=.012
BAR_HALF=.025
BAR_WIDTH=.018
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
    # Finite bar magnet: equivalent pole model outside the body,
    # with effective pole strength chosen to preserve the dipole moment.
    ux,uy=np.cos(a),np.sin(a)
    along=dx*ux+dy*uy; across=-dx*uy+dy*ux
    outside=(np.abs(along)>BAR_HALF)|(np.abs(across)>BAR_WIDTH/2)
    nx,ny=dx-BAR_HALF*ux,dy-BAR_HALF*uy
    sx,sy=dx+BAR_HALF*ux,dy+BAR_HALF*uy
    rn=np.hypot(nx,ny);rs=np.hypot(sx,sy)
    valid=outside&(rn>=BAR_WIDTH/2)&(rs>=BAR_WIDTH/2)
    rn=np.where(valid,rn,np.nan);rs=np.where(valid,rs,np.nan)
    k=MU0/(4*np.pi)*s.strength/(2*BAR_HALF)
    return k*(nx/rn**3-sx/rs**3),k*(ny/rn**3-sy/rs**3)

def total(sources,x,y):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    bx=np.zeros_like(x);by=np.zeros_like(y)
    for s in sources:
        u,v=field(s,x,y);bx+=u;by+=v
    return bx,by

def single_field_lines(s):
    """Analytic field lines of the individual idealized sources.
    For the bar magnet use the axisymmetric two-pole flux function
    psi = cos(theta_S) - cos(theta_N), in the plane through the axis.
    """
    if not s.active or s.strength==0:return []
    a=np.deg2rad(s.angle);u=np.array([np.cos(a),np.sin(a)])
    v=np.array([-u[1],u[0]]);p=np.array([s.x,s.y])
    if s.kind=="Leiter":
        t=np.linspace(0,2*np.pi*np.sign(s.strength),361)
        return [p+radius*np.column_stack((np.cos(t),np.sin(t))) for radius in [.022,.038,.06,.09,.13,.18,.25,.35]]
    if s.kind=="Homogen":
        t=np.linspace(-.65,.65,2)
        return [offset*v+t[:,None]*u for offset in np.arange(-.30,.301,.045)]
    # For each polar launch angle, solve the exact constant-flux curve
    # in polar coordinates about the center. The curve meets both poles.
    # Along each ray from the center psi decreases monotonically
    # from 2 to 0; bisection gives the radius without integration.
    result=[]
    theta=np.linspace(1e-5,np.pi-1e-5,601)
    c=np.cos(theta);sn=np.sin(theta)
    for level in [.18,.42,.72,1.05,1.4,1.7]:
        lo=np.zeros_like(theta);hi=np.full_like(theta,2.)
        for _ in range(55):
            rad=(lo+hi)/2
            x=rad*c;y=rad*sn
            psi=(x+BAR_HALF)/np.hypot(x+BAR_HALF,y)-(x-BAR_HALF)/np.hypot(x-BAR_HALF,y)
            lo=np.where(psi>level,rad,lo);hi=np.where(psi>level,hi,rad)
        rad=(lo+hi)/2
        x=np.r_[BAR_HALF,rad*c,-BAR_HALF];y=np.r_[0,rad*sn,0]
        for sign in [1,-1]:
            result.append(p+x[:,None]*u+sign*y[:,None]*v)
    return result

def neutral_points(sources):
    """Locate isolated zeroes by grid candidates and damped Newton refinement.
    Uniform zero fields and non-isolated zero sets are not marked.
    """
    if not any(s.active and s.strength!=0 and s.kind!="Homogen" for s in sources):return []
    g=np.linspace(-.20,.20,61);X,Y=np.meshgrid(g,g)
    u,v=total(sources,X,Y);mag=np.hypot(u,v)
    roots=[]
    for j in range(1,len(g)-1):
        for k in range(1,len(g)-1):
            z=mag[j,k];near=mag[j-1:j+2,k-1:k+2]
            if not np.isfinite(z) or z>np.nanmin(near):continue
            p=np.array([g[k],g[j]])
            for _ in range(25):
                b=np.array(total(sources,*p))
                if not np.all(np.isfinite(b)):break
                h=1e-5
                J=np.column_stack([(np.array(total(sources,*(p+e*h)))-np.array(total(sources,*(p-e*h))))/(2*h) for e in np.eye(2)])
                if not np.all(np.isfinite(J)):break
                sv=np.linalg.svd(J,compute_uv=False)
                if sv[0]<1e-12 or sv[-1]<sv[0]*1e-6:break
                if np.linalg.norm(b)<1e-11:
                    ref=sum(np.linalg.norm(field(s,*p)) for s in sources)
                    if ref>1e-10 and np.linalg.norm(b)<ref*1e-5 and all(np.linalg.norm(p-r)>1e-3 for r in roots):
                        roots.append(p.copy())
                    break
                step=np.linalg.solve(J,b)
                if np.linalg.norm(step)>.02:step*=.02/np.linalg.norm(step)
                p-=step
                if np.max(np.abs(p))>.20:break
    return roots

def vector_geometry(values,parallelogram=False):
    """Sequential addition; with three vectors use two successive parallelograms."""
    chain=np.vstack(([0.,0.],np.cumsum(values,axis=0)))
    helpers=[]
    if parallelogram:
        for i in range(1,len(values)):
            a=chain[i];b=values[i]
            if np.linalg.norm(a)>0 and np.linalg.norm(b)>0:
                helpers.append((np.zeros(2),b.copy(),a+b))
    return chain,helpers

def tests():
    s=Source("Leiter",0,0,10)
    assert np.allclose(field(s,.1,0),(0,2e-5),atol=1e-14)
    assert np.allclose(field(s,0,.1),(-2e-5,0),atol=1e-14)
    assert np.allclose(field(Source("Leiter",0,0,-10),.1,0),(0,-2e-5),atol=1e-14)
    assert np.isnan(field(s,0,0)[0])
    assert np.allclose(total([Source("Leiter",-.1,0,10),Source("Leiter",.1,0,10)],0,0),(0,0),atol=1e-14)
    assert np.allclose(total([Source("Leiter",-.1,0,10),Source("Leiter",.1,0,-10)],0,0),(0,4e-5),atol=1e-14)
    assert np.allclose(field(Source("Stabmagnet",0,0,1),.1,0),(1e-7/(2*BAR_HALF)*(1/(.1-BAR_HALF)**2-1/(.1+BAR_HALF)**2),0),atol=1e-14)
    assert np.allclose(field(Source("Stabmagnet",0,0,1),0,.1),(-1e-7/(.1**2+BAR_HALF**2)**1.5,0),atol=1e-14)
    assert np.allclose(field(Source("Stabmagnet",0,0,1,90),0,.1),field(Source("Stabmagnet",0,0,1),.1,0)[::-1],atol=1e-14)
    assert np.isnan(field(Source("Stabmagnet",0,0,1),0,0)[0])
    assert np.allclose(field(Source("Homogen",0,0,.1,90),.2,.3),(0,1e-4),atol=1e-14)
    assert np.allclose(field(Source("Leiter",0,0,10,active=False),0,0),(0,0))
    x=np.array([.1,.2]);y=np.zeros(2)
    assert np.allclose(field(s,x,y)[1],[2e-5,1e-5],atol=1e-14)
    roots=neutral_points(PRESETS["Gleichgerichtete Ströme"]())
    assert any(np.linalg.norm(p)<1e-5 for p in roots)
    roots=neutral_points(PRESETS["Leiter + homogenes Feld"]())
    assert any(np.linalg.norm(p-[-.08,0])<1e-5 for p in roots)
    assert neutral_points([Source("Homogen",0,0,0)])==[]
    chain,helpers=vector_geometry(np.array([[1.,0.],[0.,2.],[2.,1.]]),True)
    assert np.allclose(chain[-1],[3,3]) and len(helpers)==2
    print("17 Modelltests bestanden")

PRESETS={
"Gleichgerichtete Ströme":lambda:[Source("Leiter",-.08,0,10),Source("Leiter",.08,0,10),Source("Homogen",0,0,.025,90,False)],
"Gegenläufige Ströme":lambda:[Source("Leiter",-.08,0,10),Source("Leiter",.08,0,-10),Source("Homogen",0,0,.025,90,False)],
"Zwei Stabmagnete":lambda:[Source("Stabmagnet",-.08,0,.5,0),Source("Stabmagnet",.08,0,.5,180),Source("Homogen",0,0,.025,90,False)],
"Leiter + homogenes Feld":lambda:[Source("Leiter",0,0,10),Source("Homogen",0,0,.025,90),Source("Stabmagnet",.1,0,.5,0,False)],
"Freier Versuch":lambda:[Source("Leiter",-.08,0,10,active=False),Source("Stabmagnet",.08,0,.5,active=False),Source("Homogen",0,0,.025,90,False)]}
SPECS={"Leiter":(-20,20,.1,"Stromstärke "+r"$I$ / A"),"Stabmagnet":(0,2,.01,r"Magnetstärke $m_\mathrm{mag}$ / (A·m$^2$)"),"Homogen":(0,.5,.001,r"$B_0$ / mT")}
class GermanSlider(Slider):
    def _format(self,value):return de(value,3)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Überlagerung magnetischer Felder",fontsize=17,y=.98)
    ax=fig.add_axes([.055,.455,.45,.455])
    vec=fig.add_axes([.65,.61,.30,.29])
    read=fig.text(.60,.555,"",fontsize=10,va="top",linespacing=1.35)
    note=fig.text(.045,.018,"Sonde und Feldquellen verschieben. Einzelfeldlinien analytisch; Gesamtfeld als Pfeilfeld.",fontsize=9)
    fig.text(.045,.27,"Versuchsanordnung",weight="bold")
    preset=RadioButtons(fig.add_axes([.045,.075,.22,.18]),list(PRESETS))
    fig.text(.30,.27,"Feldquelle auswählen",weight="bold")
    choice=RadioButtons(fig.add_axes([.30,.16,.09,.095]),["1","2","3"])
    kind=RadioButtons(fig.add_axes([.40,.13,.14,.125]),["Leiter","Stabmagnet","Homogen"])
    active=CheckButtons(fig.add_axes([.30,.10,.09,.05]),["Aktiv"],[True])
    add=Button(fig.add_axes([.40,.085,.14,.032]),"Quelle hinzufügen")
    fig.text(.57,.27,"Einstellungen der Feldquelle",weight="bold")
    sx=GermanSlider(fig.add_axes([.68,.22,.21,.019]),"", -18,18,valinit=-8)
    sy=GermanSlider(fig.add_axes([.68,.18,.21,.019]),"", -18,18,valinit=0)
    strength=GermanSlider(fig.add_axes([.76,.14,.15,.019]),"", -20,20,valinit=10)
    angle=GermanSlider(fig.add_axes([.68,.10,.21,.019]),"",0,360,valinit=0,valstep=5)
    fig.text(.57,.23,r"$x$ / cm",fontsize=9);fig.text(.57,.19,r"$y$ / cm",fontsize=9)
    slabel=fig.text(.57,.15,"",fontsize=9);fig.text(.57,.11,r"$\alpha$ / °",fontsize=9)
    checks=CheckButtons(fig.add_axes([.055,.305,.45,.075]),["Einzelvektoren an der Sonde","Gesamtfeld-Pfeile","Ergebnis anzeigen"],[True,True,True])
    lines_checks=CheckButtons(fig.add_axes([.57,.305,.25,.075]),["Feldlinien einzeln","Neutralpunkte"],[False,False])
    construction=RadioButtons(fig.add_axes([.83,.305,.15,.075]),["Pfeilkette","Parallelogramm"])
    reset=Button(fig.add_axes([.30,.045,.20,.035]),"Sonde in die Mitte")
    state=dict(sources=PRESETS["Gleichgerichtete Ströme"](),probe=np.array([0.,0.]),busy=False,drag=None,grid=None,roots=None)
    X,Y=np.meshgrid(np.linspace(-.20,.20,21),np.linspace(-.20,.20,21))
    def selected():return int(choice.value_selected)-1
    def load(_=None):
        state["busy"]=True
        s=state["sources"][selected()]
        kind.set_active(["Leiter","Stabmagnet","Homogen"].index(s.kind))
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
        state["grid"]=None;state["roots"]=None;draw()
    def change_kind(name):
        if state["busy"]:return
        s=state["sources"][selected()];s.kind=name;s.strength={"Leiter":10,"Stabmagnet":.5,"Homogen":.025}[name]
        state["grid"]=None;state["roots"]=None;load()
    def set_preset(name):
        state["sources"]=PRESETS[name]();state["grid"]=None;state["roots"]=None;state["drag"]=None
        choice.set_active(0);load()
        if name=="Freier Versuch":
            note.set_text("Freier Versuch: Feldart wählen und Quelle hinzufügen. Danach Position, Stärke und Richtung einstellen.")
        else:note.set_text("Sonde und Feldquellen verschieben. Neutralpunkte numerisch gesucht; Feldlinien im Nahbereich maskiert.")
        fig.canvas.draw_idle()
    def add_source(_):
        free=[i for i,s in enumerate(state["sources"]) if not s.active]
        if not free:
            note.set_text("Alle drei Feldquellen sind aktiv. Zum Ersetzen eine Quelle deaktivieren.");fig.canvas.draw_idle();return
        idx=selected() if selected() in free else free[0]
        name=kind.value_selected
        positions=[(-.08,0),(.08,0),(0,.08)]
        x,y=positions[idx]
        state["sources"][idx]=Source(name,x,y,{"Leiter":10,"Stabmagnet":.5,"Homogen":.025}[name],0,True)
        state["grid"]=None;state["roots"]=None
        choice.set_active(idx);load()
        note.set_text("Feldquelle "+str(idx+1)+" hinzugefügt. Feldart und Einstellungen ändern oder weitere Quelle hinzufügen.")
        fig.canvas.draw_idle()
    def draw(_=None):
        if state["busy"]:return
        src=state["sources"];p=state["probe"]
        if state["grid"] is None:state["grid"]=total(src,X,Y)
        bx,by=state["grid"];mag=np.hypot(bx,by)
        individual,arrows,reveal=checks.get_status()
        lines_single,show_neutral=lines_checks.get_status()
        ax.clear();ax.set(xlim=(-20,20),ylim=(-20,20),aspect="equal",xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        ax.set_title("Magnetische Feldüberlagerung" if any(s.active for s in src) else "Leerer Versuch – Feldquelle hinzufügen")
        ax.grid(alpha=.14)
        # Direction and compressed length; color indicates magnitude on a log scale.
        if arrows and reveal and np.any(np.isfinite(mag)&(mag>1e-14)):
            scale=1e-5
            size=np.where(mag>0,np.log1p(mag/scale),0)
            size=np.minimum(size,4)
            size=np.where(size>.025,size,np.nan)
            safe=np.where(mag>0,mag,1)
            ax.quiver(X*100,Y*100,bx/safe*size,by/safe*size,np.log10(np.maximum(mag,1e-10)),
                      cmap="viridis",angles="xy",scale_units="xy",scale=2.8,pivot="mid",width=.003,
                      clim=(-7,-2))
        # Individual lines are analytic; no automatic streamplot segments.
        if lines_single:
            for i,s in enumerate(src):
                for curve in single_field_lines(s):
                    xy=curve*100
                    ax.plot(*xy.T,color=COLORS[i],lw=.95,alpha=.8,zorder=2,clip_on=True)
                    # Direction marker on a visible portion outside the source.
                    candidates=np.flatnonzero(np.all(np.abs(xy)<18.5,axis=1))
                    if len(candidates):
                        # For straight uniform lines use their midpoint in the viewport.
                        if len(xy)==2:
                            continue
                        k=int(candidates[len(candidates)//2])
                        k=min(max(k,1),len(xy)-2)
                        if s.kind=="Stabmagnet" and np.linalg.norm(curve[k]-[s.x,s.y])<BAR_WIDTH:continue
                        d=xy[k+1]-xy[k-1];n=np.linalg.norm(d)
                        if n>1e-9:
                            ax.add_patch(FancyArrowPatch(xy[k]-.45*d/n,xy[k]+.45*d/n,
                                        arrowstyle="->",mutation_scale=9,color=COLORS[i],lw=.9,zorder=3))
                if s.active and s.strength and s.kind=="Homogen":
                    a=np.deg2rad(s.angle);u=np.array([np.cos(a),np.sin(a)])
                    for offset in [-9,0,9]:
                        p0=offset*np.array([-u[1],u[0]])
                        ax.add_patch(FancyArrowPatch(p0-.5*u,p0+.5*u,arrowstyle="->",mutation_scale=9,color=COLORS[i],lw=.9,zorder=3))
        if show_neutral and reveal:
            if state["roots"] is None:state["roots"]=neutral_points(src)
            for root in state["roots"]:
                ax.scatter(*(root*100),marker="x",color="#cc4040",s=65,zorder=9)
                ax.annotate("Neutralpunkt",root*100,xytext=(5,7),textcoords="offset points",fontsize=8,color="#cc4040")
        for i,s in enumerate(src):
            if not s.active or s.kind=="Homogen":continue
            c=COLORS[i];x=s.x*100;y=s.y*100
            if s.kind=="Leiter":
                ax.add_patch(Circle((x,y),CORE*100,facecolor="white",edgecolor=c,lw=2 if i==selected() else 1.2,zorder=5))
                ax.text(x,y,"⊙" if s.strength>0 else "⊗" if s.strength<0 else "0",color=c,ha="center",va="center",fontsize=14,zorder=6)
            else:
                a=np.deg2rad(s.angle);half=BAR_HALF*100;w=BAR_WIDTH*100
                transform=Affine2D().rotate_deg(s.angle).translate(x,y)+ax.transData
                for left,col,label in [(-half,"#3976b9","S"),(0,"#c84242","N")]:
                    ax.add_patch(Rectangle((left,-w/2),half,w,transform=transform,facecolor=col,edgecolor="none",zorder=5))
                    pos=np.array([x,y])+(left+half/2)*np.array([np.cos(a),np.sin(a)])
                    ax.text(*pos,label,color="white",ha="center",va="center",weight="bold",fontsize=9,zorder=6)
                ax.add_patch(Rectangle((-half,-w/2),2*half,w,transform=transform,fill=False,edgecolor=c,lw=2 if i==selected() else 1,zorder=7))
            ax.text(x,y+(3.2 if s.kind=="Stabmagnet" else 1.7),str(i+1),color=c,ha="center",weight="bold",zorder=8)
        ax.scatter(*(p*100),marker="+",s=150,color=GREEN,lw=2.5,zorder=10)
        values=np.array([field(s,*p) for s in src])*1000
        result=values.sum(axis=0)
        if np.all(np.isfinite(values)):
            scale=5/max(np.max(np.linalg.norm(values,axis=1)),np.linalg.norm(result) if reveal else 0,1e-12)
            if individual:
                for i,v in enumerate(values):
                    if src[i].active and np.linalg.norm(v)>1e-12:
                        ax.add_patch(FancyArrowPatch(p*100,p*100+v*scale,arrowstyle="->",color=COLORS[i],mutation_scale=12,lw=2,shrinkA=0,shrinkB=0,zorder=11))
            if reveal and np.linalg.norm(result)>1e-12:
                ax.add_patch(FancyArrowPatch(p*100,p*100+result*scale,arrowstyle="->",color=GREEN,mutation_scale=14,lw=2.5,shrinkA=0,shrinkB=0,zorder=12))
        vec.clear();vec.set_aspect("equal");vec.grid(alpha=.2)
        vec.set_title("Vektoraddition an der Messsonde")
        vec.set(xlabel=r"$B_x$ / mT",ylabel=r"$B_y$ / mT")
        if np.all(np.isfinite(values)):
            chain,helpers=vector_geometry(values,construction.value_selected=="Parallelogramm")
            extent=max(.00001,np.max(np.abs(chain)),np.max(np.abs(values)))*1.3
            vec.set(xlim=(-extent,extent),ylim=(-extent,extent))
            if individual:
                for origin,b,end in (helpers if reveal else []):
                    vec.plot([origin[0],b[0],end[0]],[origin[1],b[1],end[1]],color="#718096",ls="--",lw=1)
                    vec.plot([origin[0],end[0]-b[0]],[origin[1],end[1]-b[1]],color="#718096",ls=":",lw=.8)
                for i,s in enumerate(src):
                    if s.active and np.linalg.norm(values[i])>0:
                        vec.add_patch(FancyArrowPatch(chain[i],chain[i+1],arrowstyle="->",mutation_scale=12,color=COLORS[i],lw=2,shrinkA=0,shrinkB=0))
                        perpendicular=np.array([-values[i,1],values[i,0]])/np.linalg.norm(values[i])
                        vec.text(*(chain[i]+values[i]/2+perpendicular*extent*.09),r"$\vec B_{}$".format(i+1),color=COLORS[i],fontsize=10,ha="center",va="center")
            if reveal and np.linalg.norm(result)>1e-12:
                vec.add_patch(FancyArrowPatch((0,0),result,arrowstyle="->",mutation_scale=14,color=GREEN,lw=2.6,shrinkA=0,shrinkB=0))
                perpendicular=np.array([-result[1],result[0]])/np.linalg.norm(result)
                vec.text(*(result/2-perpendicular*extent*.12),r"$\vec B_\mathrm{ges}$",color=GREEN,fontsize=10,ha="center",va="center")
            elif reveal:vec.scatter(0,0,color=GREEN,s=35)
            lines=[r"$B_{}$".format(i+1)+" = "+de(np.linalg.norm(v),5)+" mT" for i,v in enumerate(values) if src[i].active]
            if reveal:lines+= [r"$B_{\mathrm{ges},x}$ = "+de(result[0],5)+" mT   |   "+r"$B_{\mathrm{ges},y}$ = "+de(result[1],5)+" mT",
                     r"$|\vec B_\mathrm{ges}|$ = "+de(np.linalg.norm(result),5)+" mT"]
            if reveal and np.linalg.norm(result)<1e-9 and any(s.active and s.strength for s in src):lines.append("Feldaufhebung an der Sonde.")
            if not reveal:lines.append("Ergebnis ausgeblendet – selbst konstruieren.")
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
        if candidates and min(candidates)[0]<.032:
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
            state["grid"]=None;state["roots"]=None;load()
    def release(_):state["drag"]=None
    def center(_):state["probe"]=np.zeros(2);draw()
    preset.on_clicked(set_preset);choice.on_clicked(load);kind.on_clicked(change_kind);active.on_clicked(change)
    for s in [sx,sy,strength,angle]:s.on_changed(change)
    checks.on_clicked(draw);lines_checks.on_clicked(draw);construction.on_clicked(draw);reset.on_clicked(center);add.on_clicked(add_source)
    fig.canvas.mpl_connect("button_press_event",press);fig.canvas.mpl_connect("motion_notify_event",motion);fig.canvas.mpl_connect("button_release_event",release)
    load();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
