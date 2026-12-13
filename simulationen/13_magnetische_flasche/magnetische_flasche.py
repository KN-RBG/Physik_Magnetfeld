"""Magnetische Flasche – adiabatisches Führungszentrenmodell.
Python 3, numpy, matplotlib. --test: Modelltests.
B(z)=B0*(1+(ratio-1)*(z/L)**2), |z|<=L.
Die rekonstruierte Gyrobahn ist eine Näherung, keine exakte Lorentzbahn.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons
from matplotlib.ticker import FuncFormatter, MaxNLocator
E=1.602176634e-19
PARTICLES={"Elektron":(-E,9.1093837139e-31),"Proton":(E,1.67262192369e-27),"Alpha-Teilchen":(2*E,6.6446573357e-27)}
L=.15
def de(v,n=3):
    return f"{v:.{n}f}".rstrip("0").rstrip(".").replace(".",",") if n else f"{v:.0f}"
def critical(ratio):
    return np.degrees(np.arcsin(1/np.sqrt(ratio)))
def solution(q,m,B0,v,alpha,ratio):
    a=np.deg2rad(alpha)
    vp=v*np.sin(a); vz=v*np.cos(a)
    if abs(vp)<1e-12*v:vp=0.
    if abs(vz)<1e-12*v:vz=0.
    om=abs(vp)*np.sqrt(ratio-1)/L
    zm=abs(vz)/om if om else np.inf
    trapped=bool(om and zm<L*(1-1e-10))
    if vz==0:duration=2*np.pi/om
    elif trapped:duration=2*np.pi/om
    elif om:duration=np.arcsin(np.clip(L/zm,0,1))/om
    else:duration=L/abs(vz)
    t=np.linspace(0,duration,2401)
    if om:z=vz/om*np.sin(om*t); u=vz*np.cos(om*t)
    else:z=vz*t;u=np.full_like(t,vz)
    B=B0*(1+(ratio-1)*(z/L)**2)
    perp=abs(vp)*np.sqrt(B/B0)
    rho=m*perp/(abs(q)*B)
    # Integrate signed gyro phase using the trapezoid rule.
    w=q*B/m
    phase=np.r_[0,np.cumsum((w[1:]+w[:-1])/2*np.diff(t))]
    # Limit rendered gyro sampling separately: fast gyration may be undersampled.
    turns=abs(phase[-1])/(2*np.pi)
    count=int(np.clip(np.ceil(turns*25),2400,60000))
    if count>2400:
        t=np.linspace(0,duration,count+1)
        if om:z=vz/om*np.sin(om*t);u=vz*np.cos(om*t)
        else:z=vz*t;u=np.full_like(t,vz)
        B=B0*(1+(ratio-1)*(z/L)**2)
        perp=abs(vp)*np.sqrt(B/B0);rho=m*perp/(abs(q)*B)
        w=q*B/m;phase=np.r_[0,np.cumsum((w[1:]+w[:-1])/2*np.diff(t))]
    pos=np.column_stack((rho*np.cos(phase),-rho*np.sin(phase),z))
    # A local measure of the adiabatic approximation's validity.
    grad=2*B0*(ratio-1)*z/L**2
    eps=float(np.max(np.maximum(rho,np.abs(u)*m/(abs(q)*B))*np.abs(grad)/B))
    eps=max(eps,float(np.max(rho/L))*np.sqrt(ratio-1))
    return dict(t=t,z=z,u=u,B=B,perp=perp,rho=rho,pos=pos,zm=zm,trapped=trapped,eps=eps,turns=turns)
def tests():
    q,m=PARTICLES["Elektron"];v=1e6
    assert np.isclose(critical(4),30)
    a=solution(q,m,.01,v,60,4)
    assert a["trapped"]
    assert np.isclose(max(a["z"]),a["zm"],rtol=1e-5)
    assert np.allclose(a["u"]**2+a["perp"]**2,v*v,rtol=1e-10)
    assert np.allclose(a["perp"]**2/a["B"],a["perp"][0]**2/a["B"][0])
    assert np.allclose(a["rho"]*np.sqrt(a["B"]),a["rho"][0]*np.sqrt(a["B"][0]))
    b=solution(q,m,.01,v,20,4)
    assert not b["trapped"] and np.isclose(b["z"][-1],L)
    c=solution(q,m,.01,v,0,4)
    assert np.allclose(c["rho"],0) and np.isclose(c["z"][-1],L)
    d=solution(q,m,.01,v,90,4)
    assert np.allclose(d["z"],0) and d["trapped"]
    assert np.isclose(solution(q,m,.02,v,60,4)["rho"][0],a["rho"][0]/2)
    print("10 Modelltests bestanden")
class GermanSlider(Slider):
    def _format(self,value):return de(value,2)
def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Magnetische Flasche – magnetischer Teilcheneinschluss",fontsize=17,y=.98)
    ax=fig.add_axes([.035,.39,.45,.48],projection="3d")
    side=fig.add_axes([.54,.65,.42,.20])
    graph=fig.add_axes([.54,.37,.42,.18])
    status=fig.text(.04,.925,"",fontsize=12,weight="bold")
    info=fig.text(.54,.91,"",fontsize=10,va="top")
    fig.text(.04,.29,"Teilchenart",weight="bold")
    particle=RadioButtons(fig.add_axes([.04,.13,.17,.13]),list(PARTICLES))
    fig.text(.25,.29,"Parameter",weight="bold")
    specs=[(r"$B_\mathrm{min}$ / mT",1,30,10,1),(r"$B_\mathrm{max}/B_\mathrm{min}$",1.5,8,4,.5),(r"$v$ / (km/s)",100,3000,1000,50),(r"$\alpha$ / °",0,90,60,1)]
    sliders=[]
    for i,(label,lo,hi,val,step) in enumerate(specs):
        yy=.255-i*.044
        fig.text(.25,yy+.01,label,fontsize=10,va="center")
        sliders.append(GermanSlider(fig.add_axes([.40,yy,.29,.022]),"",lo,hi,valinit=val,valstep=step))
    quick=[]
    for label,x in [("0°",.40),("kritisch",.475),("90°",.56)]:
        b=Button(fig.add_axes([x,.088,.07,.025]),label)
        b.label.set_fontsize(9);quick.append(b)
    fig.text(.77,.29,"Darstellung",weight="bold")
    checks=CheckButtons(fig.add_axes([.77,.13,.20,.13]),["Magnetfeldlinien","Gesamte Bahn","Führungszentrum","Energieanteile"],[True,True,True,False])
    play=Button(fig.add_axes([.04,.035,.15,.035]),"Pause")
    restart=Button(fig.add_axes([.22,.035,.15,.035]),"Neu starten")
    reset=Button(fig.add_axes([.40,.035,.15,.035]),"Zurücksetzen")
    view=Button(fig.add_axes([.58,.035,.17,.035]),"Ansicht zurücksetzen")
    warning=fig.text(.04,.008,"",fontsize=9)
    state=dict(fraction=0.,running=True,busy=False,cache=None)
    def params():
        q,m=PARTICLES[particle.value_selected];b,ratio,v,a=[s.val for s in sliders]
        return q,m,b*.001,v*1000,a,ratio
    def draw(_=None):
        if state["busy"]:return
        q,m,B0,v,a,ratio=params()
        if state["cache"] is None:state["cache"]=solution(q,m,B0,v,a,ratio)
        d=state["cache"];k=int(state["fraction"]*(len(d["t"])-1));p=d["pos"]*100
        lines,full,guiding,energy=checks.get_status()
        elev,azim=ax.elev,ax.azim;ax.clear();ax.view_init(elev=elev,azim=azim);ax.set_proj_type("ortho")
        extent=max(15,float(np.max(d["rho"]))*100*1.25)
        ax.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-15,15))
        ax.set_box_aspect((2*extent,2*extent,30))
        ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
        ax.set_title("3D-Bahn – mit Maus drehen",fontsize=11)
        zz=np.linspace(-L,L,121);bb=1+(ratio-1)*(zz/L)**2
        if lines:
            for phi in np.arange(8)*np.pi/4:
                for base in [5,10]:
                    rr=base/np.sqrt(bb)
                    ax.plot(rr*np.cos(phi),rr*np.sin(phi),zz*100,color="#679ac4",alpha=.65,lw=.8)
        for z0 in [-15,15]:
            theta=np.linspace(0,2*np.pi,100);rad=10/np.sqrt(ratio)
            ax.plot(rad*np.cos(theta),rad*np.sin(theta),np.full(100,z0),color="#a66c3a",lw=2)
        # Exact trajectory samples are limited for responsive drawing.
        step=max(1,len(p)//12000)
        if full:ax.plot(*p[::step].T,color="#a4bdac",lw=.8)
        past=p[:k+1:step]
        ax.plot(*past.T,color="#24975b",lw=1.5);ax.scatter(*p[k],color="#24975b",s=30)
        if guiding:ax.plot([0,0],[0,0],[-15,15],ls="--",color="#78828b",lw=.8)
        ax.text2D(.02,.02,"Raumkoordinaten / cm",transform=ax.transAxes,fontsize=9)
        side.clear();side.set_title("Seitenprojektion – magnetische Spiegel",fontsize=10)
        side.set(xlim=(-16,16),ylim=(-extent,extent),xlabel=r"$z$ / cm",ylabel=r"$x$ / cm")
        side.grid(alpha=.2)
        if lines:
            for base in [-10,-5,5,10]:side.plot(zz*100,base/np.sqrt(bb),color="#679ac4",lw=1)
        if full:side.plot(p[::step,2],p[::step,0],color="#a4bdac",lw=.8)
        side.plot(past[:,2],past[:,0],color="#24975b",lw=1.5);side.scatter(p[k,2],p[k,0],color="#24975b",s=25)
        if guiding:side.axhline(0,color="#78828b",ls="--",lw=.8)
        graph.clear();graph.grid(alpha=.2)
        if energy:
            graph.plot(d["t"]*1e6,d["u"]**2/v**2,label=r"$E_\parallel/E_\mathrm{kin}$",color="#8853ad")
            graph.plot(d["t"]*1e6,d["perp"]**2/v**2,label=r"$E_\perp/E_\mathrm{kin}$",color="#24975b")
            graph.axvline(d["t"][k]*1e6,color="#677685",ls="--")
            graph.set(xlabel=r"$t$ / µs",ylim=(-.05,1.05));graph.legend(fontsize=9,loc="best")
        else:
            graph.plot(zz*100,B0*bb*1000,color="#2676b9")
            graph.scatter(d["z"][k]*100,d["B"][k]*1000,color="#24975b")
            if d["trapped"] and d["zm"]>0:
                for sign in [-1,1]:graph.axvline(sign*d["zm"]*100,color="#cc4040",ls="--")
            graph.set(xlabel=r"$z$ / cm",ylabel=r"$B$ / mT")
        for A in [side,graph]:
            for axis in (A.xaxis,A.yaxis):
                axis.set_major_locator(MaxNLocator(5));axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,2)))
        crit=critical(ratio)
        kind="Eingeschlossen" if d["trapped"] else "Grenzfall am Spiegel" if abs(a-crit)<1e-7 else "Teilchen entweicht"
        status.set_text(kind+"    |    "+r"$\alpha_\mathrm{krit}$ = "+de(crit,2)+"°")
        info.set_text(r"$B$ = "+de(d["B"][k]*1000)+" mT   |   "+r"$r_\mathrm{L}$ = "+de(d["rho"][k]*1000)+" mm\n"+r"$v_\parallel$ = "+de(d["u"][k]/1000,1)+" km/s   |   "+r"$v_\perp$ = "+de(d["perp"][k]/1000,1)+" km/s")
        warning.set_text("Adiabatisches Modell; "+("Achtung: Näherung bei diesen Parametern eingeschränkt." if d["eps"]>.1 else "Magnetisches Moment näherungsweise konstant.")+(" Schnelle Gyrobewegung ggf. unterabgetastet." if d["turns"]>2400 else ""))
        fig.canvas.draw_idle()
    def change(_=None):
        if state["busy"]:return
        state.update(cache=None,fraction=0.);draw()
    def tick():
        if state["running"]:
            state["fraction"]=min(1.,state["fraction"]+.006)
            if state["fraction"]>=1:state["running"]=False;play.label.set_text("Start")
            draw()
    def start(_):
        state.update(fraction=0.,running=True);play.label.set_text("Pause");draw()
    def toggle(_):
        if state["fraction"]>=1:state["fraction"]=0.
        state["running"]=not state["running"];play.label.set_text("Pause" if state["running"] else "Start")
    def restore(_):
        state["busy"]=True
        for s in sliders:s.reset()
        particle.set_active(0)
        for i,(a,b) in enumerate(zip(checks.get_status(),[True,True,True,False])):
            if a!=b:checks.set_active(i)
        state.update(busy=False,cache=None);ax.view_init(elev=20,azim=-60);start(None)
    def camera(_):ax.view_init(elev=20,azim=-60);draw()
    for s in sliders:s.on_changed(change)
    particle.on_clicked(change);checks.on_clicked(draw)
    quick[0].on_clicked(lambda _:sliders[3].set_val(0))
    quick[1].on_clicked(lambda _:sliders[3].set_val(critical(sliders[1].val)))
    quick[2].on_clicked(lambda _:sliders[3].set_val(90))
    play.on_clicked(toggle);restart.on_clicked(start);reset.on_clicked(restore);view.on_clicked(camera)
    ax.view_init(elev=20,azim=-60)
    timer=fig.canvas.new_timer(interval=70);timer.add_callback(tick);timer.start()
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
