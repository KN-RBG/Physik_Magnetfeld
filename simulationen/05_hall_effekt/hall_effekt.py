"""Hall-Effekt – Kursstufe. numpy und matplotlib erforderlich.
Start: python hall_effekt.py; Modelltests: python hall_effekt.py --test.
Zeitentwicklung: didaktisches Relaxationsmodell, keine reale Zeitmessung.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button, CheckButtons
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import FuncFormatter
from matplotlib.animation import FuncAnimation

E=1.602176634e-19
WIDTH=.01  # Plättchenbreite quer zum Strom: 10 mm

def drift_velocity(I,n,d,q):
    return I/(n*q*WIDTH*d)

def visual_scale(value,reference):
    # Fester, monotoner, komprimierter Maßstab für den großen Wertebereich.
    return np.log1p(abs(value)/reference)/np.log1p(1000)

def de(x,d=3):
    if abs(x)<.5*10**(-d):x=0
    return f"{x:.{d}f}".rstrip("0").rstrip(".").replace(".",",")
def hall(I,B,n,d,q):
    # I along +x, B along +z; U_H = potential(top) - potential(bottom).
    return -I*B/(n*q*d)
def test():
    u=hall(.01,.1,1e22,.001,-E)
    assert np.isclose(u,.0006241509074)
    assert np.isclose(hall(.01,.1,1e22,.001,E),-u)
    assert np.isclose(hall(-.01,.1,1e22,.001,-E),-u)
    assert np.isclose(hall(.01,-.1,1e22,.001,-E),-u)
    assert hall(0,.1,1e22,.001,-E)==0
    assert hall(.01,0,1e22,.001,-E)==0
    assert np.isclose(hall(.01,.1,2e22,.001,-E),u/2)
    assert np.isclose(hall(.01,.1,1e22,.002,-E),u/2)
    v=drift_velocity(.01,1e22,.001,-E)
    assert np.isclose(v,-.6241509074)
    assert np.isclose(drift_velocity(.01,2e22,.001,-E),v/2)
    assert np.isclose(hall(.01,.1,1e22,.001,-E),-v*.1*WIDTH)
    print("11 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,val):return de(val)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Hall-Effekt – Ladungstrennung und Hall-Spannung",fontsize=18,y=.98)
    ax=fig.add_axes([.045,.46,.49,.39])
    graph=fig.add_axes([.64,.49,.31,.32])
    status=fig.text(.055,.91,"",fontsize=12,weight="bold")
    info=fig.text(.045,.425,"",fontsize=11)
    drift_info=fig.text(.045,.39,"",fontsize=11)
    fig.text(.64,.405,r"$U_{\mathrm{H}}=-\frac{I B}{n q d}$",fontsize=17)
    fig.text(.64,.36,"$U_{\\mathrm{H}}$ = Potential oben − Potential unten",fontsize=10)
    fig.text(.035,.31,"Ladungsträger / Darstellung",weight="bold")
    carrier=RadioButtons(fig.add_axes([.035,.225,.245,.07]),["Elektronen (−$e$)","Positive Ladungsträger (+$e$)"])
    checks=CheckButtons(fig.add_axes([.035,.09,.245,.12]),["Magnetfeld","Kraftvektoren","Elektrisches Feld"],[True,True,True])
    fig.text(.33,.31,"Versuchsparameter",weight="bold")
    specs=[("$I$ / mA",-50,50,10,1),("$B$ / mT",-500,500,100,10),("Ladungsträgerdichte $n$\n/ (10²² m⁻³)",.5,10,1,.1),("$d$ / mm",.1,2,1,.1)]
    sliders=[]
    for j,(name,lo,hi,start,step) in enumerate(specs):
        y=.265-j*.052
        fig.text(.315,y+.012,name,va="center",fontsize=10)
        sliders.append(GermanSlider(fig.add_axes([.50,y,.22,.024]),"",lo,hi,valinit=start,valstep=step))
    fig.text(.79,.31,"Diagramm",weight="bold")
    names=["Zeitlicher Aufbau","$U_{\\mathrm{H}}$ gegen $I$","$U_{\\mathrm{H}}$ gegen $B$","$U_{\\mathrm{H}}$ gegen $n$","$U_{\\mathrm{H}}$ gegen $d$"]
    plots=RadioButtons(fig.add_axes([.79,.125,.18,.17]),names)
    pause=Button(fig.add_axes([.035,.04,.11,.036]),"Pause")
    reset=Button(fig.add_axes([.16,.04,.12,.036]),"Zurücksetzen")
    fig.text(.33,.035,"Breite: 10 mm. Bewegung, Ladungszahl und Pfeile schematisch; Zeitlupe ohne reale Zeitskala.",fontsize=10)
    state={"t":0.,"phase":0.,"run":True,"busy":False}
    def params():
        i,b,n,d=[s.val for s in sliders]
        return i/1000,b/1000,n*1e22,d/1000,-E if carrier.value_selected.startswith("Elektronen") else E
    def draw(_=None):
        if state["busy"]:return
        I,B,n,d,q=params()
        u=hall(I,B,n,d,q)
        t=state["t"];ratio=1-np.exp(-t)
        v=drift_velocity(I,n,d,q)
        magnetic=abs(q*v*B)
        electric=abs(u)/WIDTH*ratio
        # Same fixed nonlinear scale for both forces; equal forces have equal arrows.
        fl=.42*min(1.,visual_scale(magnetic,1e-22))
        fe=.42*min(1.,visual_scale(magnetic*ratio,1e-22))
        ef=.46*min(1.,visual_scale(electric,.001))
        current=u*ratio
        ax.clear()
        ax.set(xlim=(-1.5,1.5),ylim=(-.95,.95),aspect="equal")
        ax.axis("off")
        ax.add_patch(Rectangle((-1.15,-.49),2.3,.98,facecolor="#f4e3bf",edgecolor="#9c784b",lw=2))
        ax.text(0,.81,"Hall-Plättchen (Draufsicht)",ha="center",fontsize=13)
        ax.text(0,-.8,"Technische Stromrichtung entlang der $x$-Achse",ha="center",fontsize=10)
        showB,showF,showE=checks.get_status()
        if showB and B:
            for x in np.linspace(-1,1,7):
                for y in [-.32,0,.32]:
                    ax.text(x,y,"⊙" if B>0 else "⊗",color="#235fa8",alpha=.4,ha="center",va="center",fontsize=17)
        if I:
            s=np.sign(I)
            ax.add_patch(FancyArrowPatch((-s*.6,.69),(s*.6,.69),arrowstyle="-|>",mutation_scale=15,color="#23834a",lw=2.5))
            ax.text(0,.73,"$I$",ha="center",color="#23834a")
        # For fixed conventional current, magnetic force on either carrier sign points -sign(I*B) y.
        drift=v
        count=int(round(6+34*(n/1e22-.5)/9.5))
        rows=2 if count<=16 else 4
        cols=int(np.ceil(count/rows))
        def arrow(x,y,dx,dy,color,text):
            if abs(dx)+abs(dy)<1e-8:return
            ax.add_patch(FancyArrowPatch((x,y),(x+dx,y+dy),arrowstyle="-|>",mutation_scale=14,color=color,lw=2))
            if text:ax.text(x+dx+.035,y+dy,text,color=color,fontsize=11)
        for k in range(count):
            row=k%rows; col=k//rows
            x=-1.05+((col*2.1/cols+row*.07+state["phase"])%2.1)
            y=np.linspace(-.20,.20,rows)[row]-np.sign(I*B)*.12*ratio*min(1.,visual_scale(magnetic,1e-22))
            ax.scatter(x,y,s=75,color="#345eac" if q<0 else "#bd4b36",zorder=4)
            ax.text(x,y,"−" if q<0 else "+",color="white",ha="center",va="center",fontsize=8,zorder=5)
        if I:
            arrow(0,-.64,np.sign(v)*(.12+.65*min(1.,visual_scale(v,.01))),0,"#345eac","$v_{\\mathrm{D}}$")
        if u:
            top="+" if u>0 else "−";bottom="−" if u>0 else "+"
            for x in np.linspace(-1,1,9):
                for y,mark in [(.46,top),(-.46,bottom)]:
                    ax.text(x,y,mark,ha="center",va="center",fontsize=13,color="#b73535" if mark=="+" else "#235fa8",alpha=ratio*min(1.,visual_scale(abs(u)/WIDTH,.001)))
            if showE:
                for x in [-.8,0,.8]:
                    arrow(x,ef*.5*np.sign(u),0,-ef*np.sign(u),"#78538d","$E$" if x==.8 else "")
            if showF:
                s=-np.sign(I*B)
                arrow(-.43,0,0,fl*s,"#c93636","$F_{\\mathrm{L}}$")
                arrow(.43,0,0,-fe*s,"#23834a","$F_{\\mathrm{el}}$")
        ax.plot([1.15,1.32,1.32],[.49,.49,.15],color="#444")
        ax.plot([1.15,1.32,1.32],[-.49,-.49,-.15],color="#444")
        ax.scatter([1.32],[0],s=440,facecolor="white",edgecolor="#444",zorder=4)
        ax.text(1.32,0,"V",ha="center",va="center",zorder=5)
        status.set_text("Hall-Spannung: "+de(current*1000)+" mV     |     Gleichgewichtswert: "+de(u*1000)+" mV")
        info.set_text("Kräftegleichgewicht: "+de(ratio*100,1)+" %" if u else "Keine magnetische Ladungstrennung.")
        drift_info.set_text("Driftgeschwindigkeit: "+de(abs(v),4)+" m/s   |   Elektrisches Feld: "+de(electric,4)+" V/m")
        graph.clear();p=names.index(plots.value_selected)
        if p==0:
            xs=np.linspace(0,6,240);ys=u*(1-np.exp(-xs))*1000
            graph.plot(xs,ys,color="#78538d",lw=2)
            graph.axhline(u*1000,color="#777",ls="--",lw=1)
            graph.plot(t,current*1000,"o",color="#c93636")
            graph.set(xlim=(0,6),xlabel="Normierte Zeit $t/\\tau$")
        else:
            lo,hi=[(-50,50),(-500,500),(.5,10),(.1,2)][p-1]
            xs=np.linspace(lo,hi,240)
            ys=hall(xs/1000 if p==1 else I,xs/1000 if p==2 else B,xs*1e22 if p==3 else n,xs/1000 if p==4 else d,q)*1000
            graph.plot(xs,ys,color="#78538d",lw=2)
            graph.plot([I*1000,B*1000,n/1e22,d*1000][p-1],u*1000,"o",color="#c93636")
            graph.set(xlabel=["$I$ / mA","$B$ / mT","$n$ / (10²² m⁻³)","$d$ / mm"][p-1])
        graph.set_ylabel("$U_{\\mathrm{H}}$ / mV")
        graph.axhline(0,color="#777",lw=.7)
        graph.grid(alpha=.22)
        for axis in (graph.xaxis,graph.yaxis):axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x)))
        fig.canvas.draw_idle()
    def restart(_=None):
        if not state["busy"]:state["t"]=0;draw()
    def toggle(_):
        state["run"]=not state["run"]
        pause.label.set_text("Pause" if state["run"] else "Start")
    def restore(_):
        state["busy"]=True
        for s in sliders:s.reset()
        carrier.set_active(0);plots.set_active(0)
        for k,on in enumerate(checks.get_status()):
            if not on:checks.set_active(k)
        state.update(t=0.,phase=0.,run=True,busy=False)
        pause.label.set_text("Pause");draw()
    def tick(_):
        if state["run"]:
            I,B,n,d,q=params()
            v=drift_velocity(I,n,d,q)
            state["phase"]=(state["phase"]+.045*v)%2.1
            state["t"]=min(6,state["t"]+.07);draw()
    for s in sliders:s.on_changed(restart)
    carrier.on_clicked(restart);checks.on_clicked(draw);plots.on_clicked(draw)
    pause.on_clicked(toggle);reset.on_clicked(restore)
    anim=FuncAnimation(fig,tick,interval=80,cache_frame_data=False)
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
