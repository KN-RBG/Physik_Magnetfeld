"""Geladene Teilchen im elektrischen Längsfeld – Kursstufe.
numpy, matplotlib; python laengsfeld.py --test.
Klassisches Modell eines homogenen Feldes zwischen idealen Platten.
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
    if abs(v)<.5*10**(-k):v=0
    return f"{v:.{k}f}".rstrip("0").rstrip(".").replace(".",",")
def sci(v,k=3):
    if v==0:return "0"
    exponent=int(np.floor(np.log10(abs(v))))
    return de(v/10.**exponent,k)+" · 10"+str(exponent).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
def acceleration(q,m,U,d):
    return q*U/(m*d)
def trajectory(t,x0,v0,a):
    return x0+v0*t+.5*a*t*t,v0+a*t
def hit_time(x0,v0,a,d):
    """First positive time at either plate; infinity for stationary particle."""
    roots=[]
    for target in (0.,d):
        delta=target-x0
        if abs(a)<1e-30:
            if v0:roots.append(delta/v0)
        else:
            disc=v0*v0+2*a*delta
            if disc>=0:
                root=np.sqrt(disc)
                # Stable quadratic formula.
                w=-.5*(v0+np.copysign(root,v0 if v0 else 1))
                if w:
                    roots.extend((2*w/a,-delta/w))
                else:roots.append(-v0/a)
    return min((t for t in roots if t>0),default=np.inf)
def test():
    assert acceleration(ELEM,MP,100,.1)>0
    assert acceleration(-ELEM,ME,100,.1)<0
    assert acceleration(ELEM,MP,0,.1)==0
    assert np.isclose(hit_time(.01,2,0,.1),.045)
    assert np.isclose(hit_time(.01,0,2,.1),.3)
    assert np.isclose(hit_time(.01,0,-2,.1),.1)
    t=hit_time(.01,1,-100,.1)
    assert np.isclose(trajectory(t,.01,1,-100)[0],0,atol=1e-10)
    q,m=PARTICLES["Elektron"];d=.05;U=-100
    a=acceleration(q,m,U,d);x0=.05*d
    t=hit_time(x0,0,a,d);x,v=trajectory(t,x0,0,a)
    assert np.isclose(x,d)
    assert np.isclose(.5*m*v*v,abs(q*U)*.95,rtol=1e-10,atol=0)
    assert np.isinf(hit_time(.01,0,0,.1))
    print("10 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,val):return de(val)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Geladene Teilchen im elektrischen Längsfeld – Kursstufe",fontsize=18,y=.98)
    ax=fig.add_axes([.055,.46,.43,.37])
    graph=fig.add_axes([.57,.46,.39,.37])
    status=fig.text(.055,.91,"",fontsize=12,weight="bold")
    info=fig.text(.055,.385,"",fontsize=11)
    note=fig.text(.57,.385,"",fontsize=10)
    fig.text(.035,.32,"Teilchen / Darstellung",weight="bold")
    particles=RadioButtons(fig.add_axes([.035,.195,.23,.115]),list(PARTICLES))
    checks=CheckButtons(fig.add_axes([.035,.085,.23,.10]),["Elektrisches Feld","Geschwindigkeit $v$","Elektrische Kraft $F$"],[True,True,True])
    fig.text(.31,.32,"Versuchsparameter",weight="bold")
    specs=[("Spannung $U$ / V",-1000,1000,-100,10),("Plattenabstand $d$ / cm",2,20,5,.5),("Anfangsgeschw. $v_0$ / km/s",0,2000,0,20),("Startposition $x_0$ / % von $d$",0.5,99.5,5,.5)]
    sliders=[]
    for j,(name,lo,hi,start,step) in enumerate(specs):
        y=.27-j*.044
        fig.text(.30,y+.014,name,fontsize=10,va="center")
        sliders.append(GermanSlider(fig.add_axes([.49,y,.22,.025]),"",lo,hi,valinit=start,valstep=step))
    fig.text(.77,.32,"Diagramm / Steuerung",weight="bold")
    names=["Ort gegen Zeit","Geschwindigkeit gegen Zeit","Beschleunigung gegen Zeit","Kinetische Energie gegen Ort"]
    plots=RadioButtons(fig.add_axes([.77,.16,.22,.145]),names)
    start=Button(fig.add_axes([.31,.064,.13,.042]),"Star$t$ / Neustart")
    pause=Button(fig.add_axes([.45,.064,.12,.042]),"Pause")
    reset=Button(fig.add_axes([.58,.064,.13,.042]),"Zurücksetzen")
    fig.text(.035,.022,"$U$ = Potential links − Potential rechts. Ideales homogenes Feld; klassische Mechanik, Randfelder vernachlässigt. Animation in Zeitlupe.",fontsize=10)
    state={"fraction":0.,"running":False,"busy":False}
    def params():
        U,dc,vk,xpct=[s.val for s in sliders]
        q,m=PARTICLES[particles.value_selected]
        d=dc/100;v0=vk*1000;x0=xpct/100*d
        a=acceleration(q,m,U,d)
        end=hit_time(x0,v0,a,d)
        # A stationary particle has no finite transit time.
        duration=end if np.isfinite(end) else 1e-6
        return U,d,q,m,x0,v0,a,duration,end
    def draw(_=None):
        if state["busy"]:return
        U,d,q,m,x0,v0,a,T,end=params()
        t=state["fraction"]*T
        x,v=trajectory(t,x0,v0,a)
        x=float(np.clip(x,0,d))
        Ek=.5*m*v*v
        ax.clear()
        ax.set(xlim=(-.13,1.13),ylim=(-.36,.36),aspect="equal")
        ax.axis("off")
        # Plate distance is represented in normalized coordinates.
        for px,sign in [(0,np.sign(U)),(1,-np.sign(U))]:
            ax.add_patch(Rectangle((px-.014,-.27),.028,.54,facecolor="#d6dce4",edgecolor="#57677a",lw=1.4))
            for y in np.linspace(-.20,.20,5):
                ax.text(px-.045 if px==0 else px+.045,y,"+" if sign>0 else "−" if sign<0 else "0",ha="center",va="center",fontsize=12)
        showE,showV,showF=checks.get_status()
        def arrow(x,y,dx,color,lab):
            if abs(dx)<1e-9:return
            ax.add_patch(FancyArrowPatch((x,y),(x+dx,y),arrowstyle="-|>",mutation_scale=15,color=color,lw=2.2))
            if lab:ax.text(x+dx/2,y+.035,lab,ha="center",color=color,fontsize=11)
        if showE and U:
            for y in [-.20,.20]:
                for j in range(4):
                    center=.14+j*.24
                    s=np.sign(U);arrow(center-s*.08,y,s*.16,"#245d9b","$E$" if j==1 else "")
        ax.plot([0,1],[0,0],ls="--",color="#a0a9b5",lw=.8)
        ax.plot([x0/d,x/d],[0,0],color="#8c9fb3",lw=2,alpha=.7)
        px=x/d
        ax.scatter(px,0,s=230,color="#345eac" if q<0 else "#bd4b36",zorder=5)
        ax.text(px,0,"−" if q<0 else "+" if q==ELEM else "2+",color="white",ha="center",va="center",zorder=6,fontsize=11)
        vmax=max(abs(v0),abs(v0+a*T),1)
        if showV and v:arrow(px,.075,.23*v/vmax,"#23834a","$v$")
        if showF and a:arrow(px,-.085,.22*np.sign(a),"#c93636","$F$")
        ax.annotate("",xy=(0,-.31),xytext=(1,-.31),arrowprops=dict(arrowstyle="<->",color="#555"))
        ax.text(.5,-.35,"$d$ = "+de(d*100)+" cm",ha="center",fontsize=10)
        ax.set_title("Startposition durch Klicken oder Ziehen auf der Feldachse wählen",fontsize=11)
        ax.plot(x0/d,0,marker="|",ms=22,mew=1.5,color="#888",zorder=3)
        ax.text(x0/d,-.17,"$x_0$",ha="center",color="#666",fontsize=10)
        graph.clear()
        ts=np.linspace(0,T,401);xs,vs=trajectory(ts,x0,v0,a)
        p=names.index(plots.value_selected)
        # Choose a readable time unit from the duration.
        unit,factor=("ns",1e9) if T<1e-6 else ("µs",1e6) if T<1e-3 else ("ms",1e3)
        gx=ts*factor;cx=t*factor
        if p==0:gy=xs*100;cy=x*100;yl="$x$ / cm"
        elif p==1:gy=vs/1000;cy=v/1000;yl="$v$ / (km/s)"
        elif p==2:
            scale=max(1.,10.**int(np.floor(np.log10(abs(a))))) if a else 1.
            gy=np.full_like(ts,a/scale);cy=a/scale
            yl="$a$ / ("+sci(scale,0)+" m/s²)" if scale>1 else "$a$ / (m/s²)"
        else:
            gx=xs*100;cx=x*100;gy=.5*m*vs*vs/ELEM;cy=Ek/ELEM;yl="$E_{\\mathrm{kin}}$ / eV"
        graph.plot(gx,gy,color="#245d9b",lw=2.2)
        graph.plot(cx,cy,"o",color="#c93636",ms=7)
        graph.set(xlabel="$x$ / cm" if p==3 else "$t$ / "+unit,ylabel=yl)
        graph.grid(alpha=.22)
        for axis in (graph.xaxis,graph.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v,p:de(v,3)))
        status.set_text("$E$ = "+de(U/d/1000)+" kV/m     |     $v$ = "+de(v/1000,1)+" km/s     |     $E_{\\mathrm{kin}}$ = "+de(Ek/ELEM,2)+" eV")
        info.set_text("$x_0$ = "+de(x0*100)+" cm   |   $a$ = "+sci(a)+" m/s²   |   $F$ = "+sci(q*U/d)+" N")
        note.set_text("Platte erreicht." if state["fraction"]>=1 and np.isfinite(end) else "Teilchen ruht." if not np.isfinite(end) else "Zeit: "+de(t*factor)+" / "+de(T*factor)+" "+unit)
        fig.canvas.draw_idle()
    def change(_=None):
        if state["busy"]:return
        state.update(fraction=0.,running=False);pause.label.set_text("Pause");draw()
    def begin(_):
        state.update(fraction=0.,running=True);pause.label.set_text("Pause");draw()
    def toggle(_):
        state["running"]=not state["running"]
        pause.label.set_text("Pause" if state["running"] else "Fortsetzen")
    def tick():
        if state["running"]:
            if not np.isfinite(params()[-1]):state["running"]=False;return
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
        if event.inaxes==ax and event.xdata is not None:
            sliders[3].set_val(np.clip(round(event.xdata*200)/2,.5,99.5))
    def press(event):
        nonlocal dragging
        if event.button==1 and event.inaxes==ax and event.xdata is not None and 0<=event.xdata<=1 and abs(event.ydata or 0)<=.27:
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
