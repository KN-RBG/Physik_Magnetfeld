"""Geladene Teilchen im elektrischen Querfeld – Kursstufe.
numpy, matplotlib; python querfeld.py --test.
Homogenes Feld im idealisierten Plattenkondensator, außerhalb feldfrei.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle, FancyArrowPatch

ELEM=1.602176634e-19
ME=9.1093837139e-31
MP=1.67262192595e-27
PARTICLES={"Elektron":(-ELEM,ME),"Proton":(ELEM,MP),"Alpha-Teilchen":(2*ELEM,4*MP)}
def de(v,k=3):
    value=f"{0 if abs(v)<.5*10**(-k) else v:.{k}f}"
    return (value.rstrip("0").rstrip(".") if k else value).replace(".",",")
def sci(v,k=3):
    if not v:return "0"
    n=int(np.floor(np.log10(abs(v))))
    return de(v/10.**n,k)+" · 10"+str(n).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
def acceleration(q,m,U,d):
    return q*U/(m*d)
def roots(y,v,a,target):
    delta=target-y
    if a==0:return [delta/v] if v else []
    disc=v*v+2*a*delta
    if disc<0:return []
    w=-.5*(v+np.copysign(np.sqrt(disc),v if v else 1))
    return [2*w/a,-delta/w] if w else [-v/a]
def model(x0,y0,v0,angle,U,d,L,q,m):
    """U = Potential unten minus Potential oben; y nach oben."""
    vx=v0*np.cos(np.deg2rad(angle))
    vy=v0*np.sin(np.deg2rad(angle))
    a=acceleration(q,m,U,d)
    exit_t=(L-x0)/vx
    hits=[t for target in (-d/2,d/2) for t in roots(y0,vy,a,target) if t>0]
    collision=min(hits,default=np.inf)
    t1=min(exit_t,collision)
    hit=collision<=exit_t
    x1=x0+vx*t1
    y1=y0+vy*t1+.5*a*t1*t1
    vy1=vy+a*t1
    screen=L+.75*L
    T=t1 if hit else (screen-x0)/vx
    return dict(x0=x0,y0=y0,vx=vx,vy=vy,a=a,t1=t1,T=T,hit=hit,x1=x1,y1=y1,vy1=vy1,screen=screen,L=L,d=d,U=U,q=q,m=m)
def trajectory(p,t):
    t=np.asarray(t)
    inside=np.minimum(t,p["t1"])
    drift=np.maximum(0,t-p["t1"])
    x=p["x0"]+p["vx"]*t
    y=p["y0"]+p["vy"]*inside+.5*p["a"]*inside**2+p["vy1"]*drift
    vy=p["vy"]+p["a"]*inside
    return x,y,vy
def test():
    def p(U=0,q=-ELEM,m=ME,angle=0,x=.002,y=0):
        return model(x,y,5e6,angle,U,.04,.10,q,m)
    z=p()
    assert not z["hit"]
    assert np.isclose(trajectory(z,z["T"])[1],0)
    assert np.isclose(trajectory(z,z["T"])[0],z["screen"])
    a=p(20);b=p(-20)
    assert a["a"]<0<b["a"]
    assert np.isclose(a["y1"],-b["y1"])
    assert np.isclose(a["vy1"],a["a"]*a["t1"])
    assert np.isclose(trajectory(a,a["T"])[2],a["vy1"])
    c=p(1000)
    assert c["hit"]
    assert np.isclose(abs(c["y1"]),.02)
    s=p(20,x=.05)
    assert abs(s["y1"])<abs(a["y1"])
    x,y,v=trajectory(a,a["t1"])
    assert np.isclose(.5*ME*(v*v),-ELEM*20/.04*y,rtol=1e-10,atol=0)
    assert np.isclose(trajectory(p(angle=10),p(angle=10)["T"])[1],(.175-.002)*np.tan(np.deg2rad(10)))
    print("12 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,val):return de(val)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Geladene Teilchen im elektrischen Querfeld – Kursstufe",fontsize=18,y=.98)
    ax=fig.add_axes([.055,.48,.48,.35])
    graph=fig.add_axes([.60,.48,.36,.35])
    status=fig.text(.055,.91,"",fontsize=12,weight="bold")
    info=fig.text(.055,.405,"",fontsize=10)
    note=fig.text(.60,.405,"",fontsize=10)
    fig.text(.035,.35,"Teilchen / Darstellung",weight="bold")
    particles=RadioButtons(fig.add_axes([.035,.225,.24,.11]),list(PARTICLES))
    checks=CheckButtons(fig.add_axes([.035,.075,.25,.135]),["Elektrisches Feld","Geschwindigkeit $v$","Komponenten $v_x$, $v_y$","Kraft $F$ und Beschleunigung $a$","Gesamte Bahn"],[True,True,True,True,True])
    fig.text(.31,.35,"Versuchsparameter",weight="bold")
    specs=[("Spannung $U$ / V",-1000,1000,20,10),("Plattenabstand $d$ / cm",2,12,4,.5),("Plattenlänge $L$ / cm",4,20,10,.5),("Anfangsgeschw. $v_0$ / km/s",500,10000,5000,100),("Eintrittswinkel $\\alpha$ / °",-45,45,0,1),("Startposition $x_0$ / % von $L$",.5,99.5,2,.5),("Startposition $y_0$ / % von $d$",-49.5,49.5,0,.5)]
    sliders=[]
    for j,(name,lo,hi,start,step) in enumerate(specs):
        y=.312-j*.034
        fig.text(.30,y+.009,name,fontsize=9,va="center")
        sliders.append(GermanSlider(fig.add_axes([.49,y,.23,.019]),"",lo,hi,valinit=start,valstep=step))
    fig.text(.77,.35,"Diagramm / Steuerung",weight="bold")
    names=["Bahn $y(x)$","Ort $x(t)$, $y(t)$","Geschwindigkeit $v_x(t)$, $v_y(t)$","Beschleunigung $a_y(t)$","Kinetische Energie $E_{\\mathrm{kin}}(t)$"]
    plots=RadioButtons(fig.add_axes([.77,.17,.22,.16]),names)
    start=Button(fig.add_axes([.31,.055,.13,.04]),"Star$t$ / Neustart")
    pause=Button(fig.add_axes([.45,.055,.12,.04]),"Pause")
    reset=Button(fig.add_axes([.58,.055,.14,.04]),"Zurücksetzen")
    fig.text(.035,.018,"$U$ = Potential unten − Potential oben. Klassisches Modell: homogenes Innenfeld, außerhalb feldfrei, keine Randfelder. Animation in Zeitlupe.",fontsize=9)
    state={"fraction":0.,"running":False,"busy":False}
    def params():
        U,dc,Lc,v,angle,xp,yp=[s.val for s in sliders]
        q,m=PARTICLES[particles.value_selected]
        d=dc/100;L=Lc/100
        return model(xp/100*L,yp/100*d,v*1000,angle,U,d,L,q,m)
    def draw(_=None):
        if state["busy"]:return
        p=params();t=state["fraction"]*p["T"]
        x,y,vy=trajectory(p,t);vx=p["vx"]
        L,d=p["L"],p["d"]
        ts=np.linspace(0,p["T"],401)
        ts=np.sort(np.r_[ts,p["t1"]])
        xs,ys,vys=trajectory(p,ts)
        vmax=max(abs(vx),abs(p["vy"]),abs(p["vy1"]),1)
        # Uniform geometric scale on both axes.
        ylim=max(d*.85,float(np.max(np.abs(ys)))*1.12,L*.21)
        ax.clear()
        ax.set(xlim=(-.12*L,p["screen"]+.12*L),ylim=(-ylim,ylim),aspect="equal",xlabel="$x$ / cm",ylabel="$y$ / cm")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:de(v*100,1)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:de(v*100,1)))
        ax.grid(alpha=.15)
        ax.axhline(0,color="#999",lw=.6,ls="--")
        ax.add_patch(Rectangle((0,-d/2),L,d,facecolor="#dce8f8",alpha=.32,edgecolor="none"))
        for yy,s in [(-d/2,np.sign(p["U"])),(d/2,-np.sign(p["U"]))]:
            thickness=max(.001,L*.015)
            ax.add_patch(Rectangle((0,yy-thickness/2),L,thickness,facecolor="#b8c2ce",edgecolor="#57677a",zorder=4))
            for xx in np.linspace(.08*L,.92*L,7):
                ax.text(xx,yy+(1 if yy>0 else -1)*max(.06*d,thickness), "+" if s>0 else "−" if s<0 else "0",ha="center",va="center",fontsize=10)
        field,velocity,components,force,full=checks.get_status()
        def arrow(x,y,dx,dy,color,lab=""):
            if np.hypot(dx,dy)<1e-12:return
            ax.add_patch(FancyArrowPatch((x,y),(x+dx,y+dy),arrowstyle="-|>",mutation_scale=12,color=color,lw=1.7,zorder=6))
            if lab:ax.annotate(lab,(x+dx,y+dy),xytext=(4,4),textcoords="offset points",color=color,fontsize=10,zorder=7)
        if field and p["U"]:
            s=np.sign(p["U"])
            for j,xx in enumerate(np.linspace(.1*L,.9*L,7)):
                arrow(xx,-s*.35*d,0,s*.7*d,"#245d9b","$E$" if j==0 else "")
        ax.axvline(p["screen"],color="#666",lw=2,ls=":")
        ax.text(p["screen"],ylim*.85,"Schirm",ha="right",fontsize=9)
        if full:ax.plot(xs,ys,"--",color="#8c9fb3",lw=1.4,zorder=3)
        done=np.linspace(0,t,201)
        xd,yd,_=trajectory(p,done)
        ax.plot(xd,yd,color="#245d9b",lw=2.2,zorder=5)
        ax.scatter(p["x0"],p["y0"],marker="x",s=40,color="#666",zorder=5)
        ax.scatter(x,y,s=180,color="#345eac" if p["q"]<0 else "#bd4b36",zorder=8)
        ax.text(x,y,"−" if p["q"]<0 else "+" if p["q"]==ELEM else "2+",ha="center",va="center",color="white",fontsize=9,zorder=9)
        k=.22*L/vmax
        if velocity:arrow(x,y,k*vx,k*vy,"#23834a","$v$")
        if components:
            arrow(x,y,k*vx,0,"#467c51","$v_x$")
            arrow(x+k*vx,y,0,k*vy,"#467c51","$v_y$")
        active=(t<p["t1"] or p["hit"]) and p["a"]!=0
        if force and active:
            arrow(x,y,0,np.sign(p["a"])*.18*L,"#c93636","$F$, $a$")
        ax.set_title("Startpunkt im Kondensator durch Klicken oder Ziehen wählen",fontsize=10)
        graph.clear()
        choice=names.index(plots.value_selected)
        factor,unit=(1e9,"ns") if p["T"]<1e-6 else (1e6,"µs") if p["T"]<1e-3 else (1e3,"ms")
        tx=ts*factor
        if choice==0:
            graph.plot(xs*100,ys*100,color="#245d9b")
            graph.plot(x*100,y*100,"o",color="#c93636")
            graph.set(xlabel="$x$ / cm",ylabel="$y$ / cm")
            graph.axvline(L*100,color="#888",ls="--",lw=.8)
        elif choice==1:
            graph.plot(tx,xs*100,label="$x$",color="#245d9b")
            graph.plot(tx,ys*100,label="$y$",color="#23834a")
            graph.plot([t*factor]*2,[x*100,y*100],"o",color="#c93636")
            graph.set(ylabel="Or$t$ / cm")
        elif choice==2:
            graph.plot(tx,np.full_like(ts,vx/1000),label="$v_x$",color="#245d9b")
            graph.plot(tx,vys/1000,label="$v_y$",color="#23834a")
            graph.plot([t*factor]*2,[vx/1000,vy/1000],"o",color="#c93636")
            graph.set(ylabel="$v$ / (km/s)")
        elif choice==3:
            scale=max(1.,10.**np.floor(np.log10(abs(p["a"])))) if p["a"] else 1.
            graph.plot([0,p["t1"]*factor],[p["a"]/scale]*2,color="#245d9b")
            if not p["hit"]:
                graph.plot([p["t1"]*factor]*2,[p["a"]/scale,0],color="#245d9b")
                graph.plot([p["t1"]*factor,p["T"]*factor],[0,0],color="#245d9b")
            graph.plot(t*factor,p["a"]/scale if active else 0,"o",color="#c93636")
            graph.set(ylabel="$a_y$ / ("+(sci(scale,0)+" " if scale>1 else "")+"m/s²)")
        else:
            energies=.5*p["m"]*(vx*vx+vys*vys)/ELEM
            graph.plot(tx,energies,color="#245d9b")
            graph.plot(t*factor,.5*p["m"]*(vx*vx+vy*vy)/ELEM,"o",color="#c93636")
            graph.set(ylabel="$E_{\\mathrm{kin}}$ / eV")
        if choice!=0:
            graph.set_xlabel("$t$ / "+unit)
            graph.axvline(p["t1"]*factor,color="#888",ls="--",lw=.8)
        if choice in (1,2):graph.legend(fontsize=9)
        graph.grid(alpha=.22)
        for axis in (graph.xaxis,graph.yaxis):axis.set_major_formatter(FuncFormatter(lambda v,pos:de(v,3)))
        status.set_text("$E$ = "+de(p["U"]/d/1000)+" kV/m    |    $v_x$ = "+de(vx/1000,1)+" km/s    |    $v_y$ = "+de(vy/1000,1)+" km/s")
        info.set_text("$x_0$ = "+de(p["x0"]*100)+" cm; $y_0$ = "+de(p["y0"]*100)+" cm   |   $a_y$ im Feld = "+sci(p["a"])+" m/s²\n$F_y$ im Feld = "+sci(p["q"]*p["U"]/d)+" N")
        if p["hit"]:
            note.set_text("Plattenkollision: kein Austritt aus dem Feld.\n"+("Platte erreicht." if state["fraction"]>=1 else "Zeit: "+de(t*factor)+" "+unit))
        else:
            _,screen_y,_=trajectory(p,p["T"])
            note.set_text("Austritt: $y$ = "+de(p["y1"]*100)+" cm; $\\alpha$ = "+de(np.rad2deg(np.arctan2(p["vy1"],vx)),1)+"°\nSchirm: $y$ = "+de(screen_y*100)+" cm; $\\Delta y$ = "+de((screen_y-p["y0"])*100)+" cm")
        fig.canvas.draw_idle()
    def change(_=None):
        if state["busy"]:return
        state.update(fraction=0.,running=False);pause.label.set_text("Pause");draw()
    def begin(_):
        state.update(fraction=0.,running=True);pause.label.set_text("Pause");draw()
    def toggle(_):
        if state["fraction"]>=1:return
        state["running"]=not state["running"];pause.label.set_text("Pause" if state["running"] else "Fortsetzen")
    def tick():
        if state["running"]:
            state["fraction"]=min(1.,state["fraction"]+.012)
            if state["fraction"]>=1:state["running"]=False
            draw()
    def restore(_):
        state["busy"]=True
        for s in sliders:s.reset()
        particles.set_active(0);plots.set_active(0)
        for j,on in enumerate(checks.get_status()):
            if not on:checks.set_active(j)
        state["busy"]=False;change()
    dragging=False
    def position(event):
        if event.inaxes!=ax or event.xdata is None or event.ydata is None:return
        p=params()
        state["busy"]=True
        sliders[5].set_val(np.clip(round(event.xdata/p["L"]*200)/2,.5,99.5))
        sliders[6].set_val(np.clip(round(event.ydata/p["d"]*200)/2,-49.5,49.5))
        state["busy"]=False;change()
    def press(event):
        nonlocal dragging
        p=params()
        if event.button==1 and event.inaxes==ax and event.xdata is not None and 0<=event.xdata<=p["L"] and abs(event.ydata)<=p["d"]/2:
            dragging=True;position(event)
    def motion(event):
        if dragging:position(event)
    def release(event):
        nonlocal dragging
        dragging=False
    fig.canvas.mpl_connect("button_press_event",press)
    fig.canvas.mpl_connect("motion_notify_event",motion)
    fig.canvas.mpl_connect("button_release_event",release)
    for s in sliders:s.on_changed(change)
    particles.on_clicked(change);checks.on_clicked(draw);plots.on_clicked(draw)
    start.on_clicked(begin);pause.on_clicked(toggle);reset.on_clicked(restore)
    timer=fig.canvas.new_timer(interval=40);timer.add_callback(tick);timer.start()
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
