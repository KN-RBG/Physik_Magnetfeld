"""Magnetfeld einer Spule – Kursstufe. Benötigt numpy, matplotlib.
python lange_spule.py --test: Modelltests.
Luftspule: kontinuierliche Windungsverteilung; Feldquerschnitt per Biot-Savart.
Kernmodus: ideale lange Spule, lineares Material, keine Streufelder/Sättigung.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button
from matplotlib.patches import Rectangle, Circle
from matplotlib.ticker import FuncFormatter

MU0=4*np.pi*1e-7
def de(x,k=3):
    if abs(x)<.5*10**(-k):x=0
    return f"{x:.{k}f}".rstrip("0").rstrip(".").replace(".",",")
def ideal(N,I,L,mur=1):
    return MU0*mur*N*I/L
def axial(x,N,I,L,R):
    x=np.asarray(x)
    a=x+L/2;b=x-L/2
    return ideal(N,I,L)/2*(a/np.sqrt(a*a+R*R)-b/np.sqrt(b*b+R*R))
def section(X,Y,L,R):
    """Feld pro Einheitsstrom und Windung, x Achse der Spule.
    Integration über gleichmäßig verteilte Stromschleifen."""
    bx=np.zeros_like(X);by=np.zeros_like(Y)
    m=40;k=64
    angles=(np.arange(k)+.5)*2*np.pi/k
    c=np.cos(angles);s=np.sin(angles)
    for pos in -L/2+(np.arange(m)+.5)*L/m:
        dx=X[...,None]-pos
        dy=Y[...,None]-R*c
        dz=-R*s
        r2=dx*dx+dy*dy+dz*dz
        inv=np.maximum(r2,1e-12)**(-1.5)
        bx+=np.sum((R*R-R*c*Y[...,None])*inv,axis=-1)
        by+=np.sum(R*c*dx*inv,axis=-1)
    factor=MU0/(2*k*m)
    mask=(np.abs(X)<=L/2+.003)&(np.abs(np.abs(Y)-R)<.003)
    return np.ma.array(bx*factor,mask=mask),np.ma.array(by*factor,mask=mask)
def flux_function(X,Y,L,R):
    """Axisymmetric poloidal flux divided by 2*pi: psi = r*A_phi.
    Its level curves are magnetic field lines in a meridional plane.
    Current and winding number only scale psi, not its contour geometry."""
    rho=np.abs(Y)
    psi=np.zeros_like(X,dtype=float)
    m,k=64,96
    angle=(np.arange(k)+.5)*2*np.pi/k
    c=np.cos(angle)
    # Finite wire radius regularizes the vector potential near the winding.
    a=.0007
    for pos in -L/2+(np.arange(m)+.5)*L/m:
        dist2=(X[...,None]-pos)**2+rho[...,None]**2+R**2-2*rho[...,None]*R*c+a*a
        psi+=np.sum(R*c/np.sqrt(dist2),axis=-1)
    return MU0*rho*psi/(2*k*m)

def draw_flux(ax,X,Y,psi,direction):
    # Positive levels in both half planes; no artificial breaks at the coil.
    peak=float(np.max(psi))
    if peak<=0:return
    levels=peak*np.array([.008,.015,.028,.05,.085,.13,.20,.29,.40,.52,.65,.78,.90])
    cs=ax.contour(X,Y,psi,levels=levels,colors=["#245d9b"],linewidths=.95,zorder=3)
    # Contour orientation from psi: Bx=(1/r)*dpsi/dr, Br=-(1/r)*dpsi/dx.
    dx=X[0,1]-X[0,0];dy=Y[1,0]-Y[0,0]
    gy,gx=np.gradient(psi,dy,dx)
    for paths in cs.allsegs:
        for path in paths:
            if len(path)<12:continue
            ds=np.linalg.norm(np.diff(path,axis=0),axis=1)
            arc=np.r_[0,np.cumsum(ds)]
            if arc[-1]<.04:continue
            for fraction in ([.3,.7] if arc[-1]>.22 else [.5]):
                j=int(np.clip(np.searchsorted(arc,fraction*arc[-1]),2,len(path)-3))
                p=path[j];tangent=path[j+2]-path[j-2]
                ix=int(np.clip(round((p[0]-X[0,0])/dx),0,X.shape[1]-1))
                iy=int(np.clip(round((p[1]-Y[0,0])/dy),0,Y.shape[0]-1))
                if abs(p[1])<1e-8:continue
                field=direction*np.sign(p[1])*np.array([gy[iy,ix],-gx[iy,ix]])
                if np.dot(tangent,field)<0:tangent=-tangent
                norm=np.linalg.norm(tangent)
                if norm<1e-12:continue
                v=tangent/norm*.008
                ax.annotate("",xy=p+v/2,xytext=p-v/2,
                            arrowprops=dict(arrowstyle="-|>",color="#245d9b",lw=.9,mutation_scale=9),
                            zorder=4)

def test():
    N,I,L,R=200,2,.2,.025
    b=ideal(N,I,L)
    assert np.isclose(b,8*np.pi*1e-4)
    assert np.isclose(axial(0,N,I,L,R),b/np.sqrt(1+(2*R/L)**2))
    assert np.isclose(axial(.07,N,I,L,R),axial(-.07,N,I,L,R))
    assert axial(0,N,0,L,R)==0
    assert np.isclose(axial(0,N,-I,L,R),-axial(0,N,I,L,R))
    assert abs(axial(L,N,I,L,R))<abs(axial(0,N,I,L,R))
    assert np.isclose(ideal(N,I,L,100),100*b)
    assert np.isclose(axial(0,N,I,L,.0001),b,rtol=1e-5)
    x=np.array([[0.,.04]]);y=np.zeros_like(x)
    bx,by=section(x,y,L,R)
    assert np.allclose(bx*N*I,axial(x,N,I,L,R),rtol=.02)
    assert np.allclose(by,0,atol=1e-10)
    xx,yy=np.meshgrid(np.linspace(-.1,.1,11),np.linspace(-.05,.05,11))
    psi=flux_function(xx,yy,L,R)
    assert np.allclose(psi,psi[::-1,:],atol=1e-15)
    assert np.allclose(psi[5,:],0,atol=1e-15)
    print("12 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,val):return de(val)
class MuSlider(Slider):
    def _format(self,val):return de(10**val,1)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Magnetfeld einer Spule – Kursstufe",fontsize=18,y=.98)
    ax=fig.add_axes([.055,.43,.49,.40])
    graph=fig.add_axes([.64,.48,.32,.33])
    status=fig.text(.055,.91,"",fontsize=12,weight="bold")
    info=fig.text(.055,.385,"",fontsize=10)
    note=fig.text(.64,.39,"",fontsize=10,va="top")
    fig.text(.035,.32,"Modell / Darstellung",weight="bold")
    modes=RadioButtons(fig.add_axes([.035,.225,.26,.085]),["Endliche Luftspule","Ideale lange Spule mit Kern"])
    checks=CheckButtons(fig.add_axes([.035,.105,.25,.10]),["Magnetfeldlinien","Hallsonde","Vergleich mit idealer Spule"],[True,True,True])
    fig.text(.33,.32,"Spulenparameter",weight="bold")
    specs=[("Windungszahl $N$",20,1000,200,20),("$I$ / A",-5,5,2,.1),("Länge $l$ / cm",5,40,20,1),("Radius $R$ / cm",1,8,2.5,.5),("Permeabilität $\\mu_{\\mathrm{r}}$",0,4,0,.01),("Sondenposition $x$ / cm",-30,30,0,.5)]
    sliders=[]
    for j,(name,lo,hi,start,step) in enumerate(specs):
        y=.278-j*.044
        fig.text(.315,y+.012,name,va="center",fontsize=10)
        cls=MuSlider if j==4 else GermanSlider
        sliders.append(cls(fig.add_axes([.46,y,.25,.022]),"",lo,hi,valinit=start,valstep=step))
    fig.text(.79,.32,"Diagramm",weight="bold")
    names=["$B$ entlang der Achse","$B$ gegen $N$","$B$ gegen $I$","$B$ gegen $l$","$B$ gegen $R$","$B$ gegen $\\mu_{\\mathrm{r}}$"]
    plots=RadioButtons(fig.add_axes([.79,.11,.18,.19]),names)
    reset=Button(fig.add_axes([.79,.045,.18,.043]),"Zurücksetzen")
    fig.text(.035,.04,"Hallsonde auf der Achse mit der Maus verschieben.",fontsize=10)
    gridx=np.linspace(-.30,.30,241);gridy=np.linspace(-.13,.13,121)
    X,Y=np.meshgrid(gridx,gridy)
    cache={"key":None,"field":None}
    busy=False;dragging=False;dirty=False

    def params():
        N,I,lc,rc,m,x=([s.val for s in sliders])
        core=modes.value_selected.startswith("Ideale")
        return N,I,lc/100,rc/100,10**m if core else 1,x/100,core
    def draw(_=None):
        if busy:return
        N,I,L,R,mur,x,core=params()
        fields,probe,compare=checks.get_status()
        b0=ideal(N,I,L,mur)
        bcenter=b0 if core else float(axial(0,N,I,L,R))
        inside=abs(x)<=L/2
        bprobe=(b0 if inside else np.nan) if core else float(axial(x,N,I,L,R))
        ax.clear()
        if core and mur>1:
            ax.add_patch(Rectangle((-L/2,-R),L,2*R,facecolor="#ccd1d9",edgecolor="#84909b",alpha=.7,zorder=1))
            ax.text(0,-R*.55,"Linearer Kern",ha="center",fontsize=10)
        if fields and I:
            if core:
                # The ideal model specifies only the interior field.
                for y in np.linspace(-.8*R,.8*R,7):
                    ax.annotate("",xy=(np.sign(I)*L*.43,y),xytext=(-np.sign(I)*L*.43,y),
                                arrowprops=dict(arrowstyle="->",color="#245d9b",lw=1.3))
            else:
                key=(L,R)
                if cache["key"]!=key:
                    cache["field"]=flux_function(X,Y,L,R);cache["key"]=key
                draw_flux(ax,X,Y,cache["field"],np.sign(I))
        ax.add_patch(Rectangle((-L/2,-R),L,2*R,fill=False,edgecolor="#a66b35",lw=1.4,zorder=4))
        for p in np.linspace(-L/2,L/2,min(22,max(6,int(N/25)))):
            for y,sgn in [(R,1),(-R,-1)]:
                ax.add_patch(Circle((p,y),.0032,facecolor="white",edgecolor="#a66b35",zorder=5))
                ax.text(p,y,"⊙" if I*sgn>0 else "⊗" if I*sgn<0 else "–",
                        ha="center",va="center",fontsize=7,color="#875222",zorder=6)
        ax.axhline(0,color="#777",lw=.7,ls="--",zorder=2)
        if probe:
            ax.plot(x,0,"s",ms=9,color="#23834a",zorder=8)
            ax.annotate("Hallsonde",(x,0),xytext=(0,12),textcoords="offset points",ha="center",color="#23834a",fontsize=10,zorder=9)
        ax.set(xlim=(-.30,.30),ylim=(-.13,.13),aspect="equal",xlabel="$x$ / cm",ylabel="$y$ / cm")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:de(v*100,1)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:de(v*100,1)))
        ax.set_title("Ideales Innenfeld (Außenfeld nicht modelliert)" if core else "Berechnetes Feld im Längsschnitt",fontsize=11)
        status.set_text("$B$ an der Sonde: "+(de(bprobe*1000)+" mT" if np.isfinite(bprobe) else "außerhalb des Modellbereichs")+"     |     $B$ in der Mitte: "+de(bcenter*1000)+" mT")
        if core:
            info.set_text("Linearer Kern: $\\mu_{\\mathrm{r}}$ = "+de(mur,1)+"   |   Keine Sättigung, keine Entmagnetisierung.")
            note.set_text("Ideales Modell: "+r"$B=\mu_0\mu_{\mathrm{r}} NI/l$"+"\nNur Innenfeld gültig; große $B$-Werte sind formale Modellwerte.")
        else:
            ratio=1/np.sqrt(1+(2*R/L)**2)
            info.set_text("$l/R$ = "+de(L/R)+"   |   $B_{\\mathrm{Mitte}}/B_{\\mathrm{ideal}}$ = "+de(ratio*100,1)+" %   |   $\\mu_{\\mathrm{r}}$ = 1")
            note.set_text("Luftspule: endliche Länge, gleichmäßig verteilte Windungen.\n"+r"$B_{\mathrm{ideal}}=\mu_0 NI/l$"+" = "+de(b0*1000)+" mT")
        graph.clear();p=names.index(plots.value_selected)
        if p==0:
            xs=np.linspace(-.30,.30,501)
            if core:
                graph.plot([-L/2*100,L/2*100],[b0*1000,b0*1000],color="#245d9b",lw=2.3)
                graph.axvspan(-L/2*100,L/2*100,color="#ccd1d9",alpha=.3)
            else:
                graph.plot(xs*100,axial(xs,N,I,L,R)*1000,color="#245d9b",lw=2.3)
                if compare:graph.plot([-L/2*100,L/2*100],[b0*1000]*2,"--",color="#888",label="Ideal (Innenfeld)")
                graph.axvspan(-L/2*100,L/2*100,color="#a66b35",alpha=.08)
            if probe and np.isfinite(bprobe):graph.plot(x*100,bprobe*1000,"o",color="#23834a")
            graph.set(xlim=(-30,30),xlabel="$x$ / cm")
        else:
            lo,hi=[(20,1000),(-5,5),(5,40),(1,8),(1,10000)][p-1]
            xs=np.geomspace(lo,hi,240) if p==5 else np.linspace(lo,hi,240)
            nn=xs if p==1 else N;ii=xs if p==2 else I
            ll=xs/100 if p==3 else L;rr=xs/100 if p==4 else R
            mm=xs if p==5 else mur
            if p==5 and not core:
                graph.text(.5,.5,"Für $\\mu_{\\mathrm{r}}$ ≠ 1 bitte Kernmodell wählen.",ha="center",va="center",transform=graph.transAxes)
                graph.set_xscale("log");graph.set_xlim(1,10000)
            else:
                ys=(ideal(nn,ii,ll,mm)+np.zeros_like(xs)) if core else axial(0,nn,ii,ll,rr)+np.zeros_like(xs)
                graph.plot(xs,ys*1000,color="#245d9b",lw=2.3)
                if compare and not core:graph.plot(xs,(ideal(nn,ii,ll)+np.zeros_like(xs))*1000,"--",color="#888",label="Ideal")
                cur=[N,I,L*100,R*100,mur][p-1]
                graph.plot(cur,bcenter*1000,"o",color="#23834a")
                if p==5:graph.set_xscale("log")
            graph.set_xlabel(["$N$","$I$ / A","$l$ / cm","$R$ / cm","$\\mu_{\\mathrm{r}}$"][p-1])
        graph.set_ylabel("$B_x$ / mT" if p==0 else "$B_x$(Mitte) / mT")
        graph.axhline(0,color="#777",lw=.7);graph.grid(alpha=.22)
        graph.xaxis.set_major_formatter(FuncFormatter(lambda v,p:de(v,2)))
        graph.yaxis.set_major_formatter(FuncFormatter(lambda v,p:de(v,3)))
        if graph.get_legend_handles_labels()[0]:graph.legend(fontsize=9)
        sliders[4].set_active(core)
        sliders[4].ax.set_alpha(1 if core else .45)
        fig.canvas.draw_idle()
    def change(_):
        nonlocal dirty
        if not busy:dirty=True
    def move(event):
        if dragging and event.inaxes==ax and event.xdata is not None:
            sliders[5].set_val(np.clip(round(event.xdata*200)/2,-30,30))
            draw()
    def press(event):
        nonlocal dragging
        if event.inaxes==ax and event.button==1 and checks.get_status()[1]:
            dragging=True;move(event)
    def release(event):
        nonlocal dragging,dirty
        dragging=False
        if dirty:dirty=False;draw()
    def restore(_):
        nonlocal busy,dirty
        busy=True
        for s in sliders:s.reset()
        modes.set_active(0);plots.set_active(0)
        for k,on in enumerate(checks.get_status()):
            if not on:checks.set_active(k)
        busy=False;dirty=False;draw()
    for s in sliders:s.on_changed(change)
    def change_model(_):
        nonlocal dirty
        if modes.value_selected == "Endliche Luftspule":
            sliders[4].set_val(0)  # log10(mu_r) = 0 entspricht mu_r = 1
        dirty=False
        draw()
    modes.on_clicked(change_model);checks.on_clicked(draw);plots.on_clicked(draw);reset.on_clicked(restore)
    fig.canvas.mpl_connect("button_press_event",press)
    fig.canvas.mpl_connect("motion_notify_event",move)
    fig.canvas.mpl_connect("button_release_event",release)
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
