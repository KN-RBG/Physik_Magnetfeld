"""Massenspektrometer nach Bainbridge – idealisiertes Modell für die Kursstufe.
Python 3, numpy, matplotlib. --test führt Modelltests aus.
Ionenquelle, Beschleunigung, idealer Geschwindigkeitsfilter, 180°-Ablenkmagnet.
Isotopenmassen als ganzzahlige Massenzahlen angenähert; keine realen Häufigkeiten.
"""
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

E=1.602176634e-19
U_ATOM=1.66053906660e-27
GROUPS={"Neon": [20,21,22], "Magnesium":[24,25,26],
        "Chlor":[35,37], "Unbekannte Probe":[28,29,30]}
COLORS=["#268953","#8853ad","#ce8030"]
BLUE="#2475bd"
RED="#cc4040"
D_MAX=.65
FILTER_LENGTH=.10
FILTER_GAP=.04
APERTURE=.0015

def de(v,n=3):
    return f"{v:.{n}f}".rstrip("0").rstrip(".").replace(".",",") if n else f"{v:.0f}"

def sci(v,n=3):
    if v==0:return "0"
    e=int(np.floor(np.log10(abs(v))))
    a=round(v/10**e,n)
    if abs(a)>=10:a/=10;e+=1
    return de(a,n)+" · 10"+str(e).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))

def acceleration(U,m,q):
    return np.sqrt(2*abs(q)*U/m)

def radius(m,q,v,B):
    return m*v/(abs(q)*abs(B)) if B else np.inf

def inferred_mass(d,q,v,B):
    return abs(q)*abs(B)*d/(2*v)

def selected_velocity(Ef,Bf):
    return Ef/Bf if Bf and Ef/Bf>0 else None

def required_voltage(m,q,v):
    return m*v*v/(2*abs(q))

def crossed(t,q,m,Ef,Bf,v):
    t=np.asarray(t,dtype=float)
    w=q*Bf/m
    p=w*t
    a=q*(Ef-v*Bf)/m
    h=np.divide(6*(p-np.sin(p)),p**3,out=np.ones_like(p),where=np.abs(p)>=.001)
    h=np.where(np.abs(p)<.001,1-p*p/20,h)
    x=v*t+a*w*t**3*h/6
    y=a*t*t/2*np.sinc(p/(2*np.pi))**2
    vx=v+a*w*t*t/2*np.sinc(p/(2*np.pi))**2
    vy=a*t*np.sinc(p/np.pi)
    return np.stack((x,y),axis=-1),np.stack((vx,vy),axis=-1)

def filter_path(m,q,U,Ef,Bf):
    v=acceleration(U,m,q)
    t=np.linspace(0,8*FILTER_LENGTH/v,4001)
    p,u=crossed(t,q,m,Ef,Bf,v)
    bad=np.flatnonzero((p[:,0]>=FILTER_LENGTH)|(p[:,0]<-1e-10)|(abs(p[:,1])>=FILTER_GAP/2))
    if not len(bad):return p,False,v
    i=bad[0];lo=t[max(0,i-1)];hi=t[i]
    for _ in range(35):
        mid=(lo+hi)/2
        a,_=crossed(mid,q,m,Ef,Bf,v)
        if a[0]>=FILTER_LENGTH or a[0]<-1e-10 or abs(a[1])>=FILTER_GAP/2:hi=mid
        else:lo=mid
    a,b=crossed(hi,q,m,Ef,Bf,v)
    p=np.vstack((p[:i],a))
    passed=bool(a[0]>=FILTER_LENGTH-1e-9 and abs(a[1])<=APERTURE and b[0]>0)
    return p,passed,v

def tests():
    m=20*U_ATOM;q=E;v=1e5;B=.2;Ef=1000;Bf=.01
    assert np.isclose(acceleration(required_voltage(m,q,v),m,q),v)
    assert np.isclose(radius(2*m,q,v,B),2*radius(m,q,v,B))
    assert np.isclose(radius(m,2*q,v,B),radius(m,q,v,B)/2)
    assert np.isclose(radius(m,q,v,2*B),radius(m,q,v,B)/2)
    assert np.isclose(inferred_mass(2*radius(m,q,v,B),q,v,B)/m,1)
    assert selected_velocity(Ef,Bf)==v
    assert selected_velocity(-Ef,Bf) is None
    assert radius(m,q,v,0)==np.inf
    p,passed,_=filter_path(m,q,required_voltage(m,q,v),Ef,Bf)
    assert passed and np.max(np.abs(p[:,1]))<1e-10
    p,u=crossed(1e-7,q,m,1000,0,v)
    assert np.isclose(p[1],q*1000/m*.5e-14)
    assert np.isclose(np.linalg.norm(crossed(1e-6,q,m,0,Bf,v)[1]),v)
    print("11 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,value):return de(value,2)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Massenspektrometer – Geschwindigkeitsselektion und Isotopentrennung",fontsize=17,y=.98)
    ax=fig.add_axes([.055,.43,.57,.45])
    spec=fig.add_axes([.69,.67,.28,.19])
    read=fig.text(.69,.61,"",fontsize=10,va="top",linespacing=1.4)
    status=fig.text(.045,.92,"",fontsize=11,weight="bold")
    fig.text(.04,.31,"Probe und Ladung",weight="bold")
    group=RadioButtons(fig.add_axes([.04,.15,.17,.14]),list(GROUPS))
    charge=RadioButtons(fig.add_axes([.04,.08,.17,.06]),["Einfach positiv","Zweifach positiv"])
    fig.text(.24,.31,"Parameter",weight="bold")
    sliders=[]
    for i,(label,lo,hi,val,step) in enumerate([
        (r"Filterfeld $E_y$ / (V/m)",200,2000,1000,25),
        (r"Filterfeld $B_\mathrm{F}$ / mT",5,25,10,.5),
        (r"Ablenkfeld $B_\mathrm{A}$ / mT",100,500,200,5),
        (r"Beschleunigung $U_\mathrm{B}$ / V",100,5000,1000,25),
        (r"Messabstand $d_\mathrm{m}$ / cm",1,65,21,.1)]):
        yy=.27-i*.042
        fig.text(.24,yy+.01,label,fontsize=9,va="center")
        sliders.append(GermanSlider(fig.add_axes([.44,yy,.18,.021]),"",lo,hi,valinit=val,valstep=step))
    fig.text(.69,.31,"Betriebsart",weight="bold")
    mode=RadioButtons(fig.add_axes([.69,.22,.28,.075]),["Idealer Filter: Gemisch","Feste Beschleunigungsspannung"])
    checks=CheckButtons(fig.add_axes([.69,.09,.28,.115]),["Massenzahlen einblenden","Magnetfeldsymbole","Messlinie"],[True,True,True])
    record=Button(fig.add_axes([.04,.035,.15,.035]),"Messwert aufnehmen")
    reset=Button(fig.add_axes([.22,.035,.13,.035]),"Zurücksetzen")
    match=Button(fig.add_axes([.37,.035,.24,.035]),"Spannung für erstes Isotop")
    save=Button(fig.add_axes([.69,.035,.15,.035]),"CSV speichern")
    note=fig.text(.04,.009,"",fontsize=9)
    state={"busy":False,"rows":[]}
    def params():
        ef,bf,ba,ub,dm=[s.val for s in sliders]
        return ef,bf*.001,ba*.001,ub,dm*.01,E*(1+int(charge.value_selected=="Zweifach positiv"))
    def draw(_=None):
        if state["busy"]:return
        ef,bf,ba,ub,dm,q=params()
        v=selected_velocity(ef,bf)
        ideal=mode.value_selected.startswith("Idealer")
        reveal,field,measurement=checks.get_status()
        masses=GROUPS[group.value_selected]
        ax.clear()
        ax.set(xlim=(-26,39),ylim=(-6,70),aspect="equal",xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        ax.set_title("Ionenquelle, Geschwindigkeitsfilter und Ablenkmagnet",fontsize=11)
        ax.add_patch(Rectangle((-25,-2),5,4,facecolor="#9daab5"))
        ax.text(-22.5,-4,"Quelle",ha="center",fontsize=9)
        ax.add_patch(Rectangle((-19,-2),9,4,facecolor="#edf1f4",edgecolor="#aab5bf"))
        ax.text(-14.5,3.8,"Beschleunigung",ha="center",fontsize=9)
        ax.add_patch(Rectangle((-10,-2),10,4,facecolor="#edf4fa",edgecolor="none"))
        for y in [-2,2]:ax.plot([-10,0],[y,y],color="#718096",lw=3)
        ax.text(-5,3.8,"Wien-Filter",ha="center",fontsize=9)
        ax.plot([0,0],[0,65],color="#536478",lw=3)
        ax.text(-1,66,"Detektor",ha="right",fontsize=10)
        ax.add_patch(Rectangle((0,0),37,65,facecolor="#eef4fa",edgecolor="#bdcbd6",zorder=-5))
        if field:
            for x in range(5,37,8):
                for y in range(5,65,8):ax.text(x,y,"⊗",color=BLUE,alpha=.45,ha="center",va="center")
            ax.text(35,67,r"$B_\mathrm{A}$",color=BLUE,ha="right")
        hits=[]
        for i,A in enumerate(masses):
            m=A*U_ATOM;c=COLORS[i]
            if ideal:
                path=np.array([[0,0],[FILTER_LENGTH,0]])
                passed=True;speed=v
            else:
                path,passed,speed=filter_path(m,q,ub,ef,bf)
            ax.plot([-25,-10],[0,0],color=c,lw=1.2,alpha=.7)
            ax.plot(path[:,0]*100-10,path[:,1]*100,color=c,lw=1.5)
            if passed:
                # The ideal analyser accepts an on-axis, collimated beam at v_sel.
                # Finite-aperture deviations in the filter are not propagated here.
                rad=radius(m,q,v,ba);d=2*rad
                theta=np.linspace(0,np.pi,401)
                x=rad*np.sin(theta)*100;y=rad*(1-np.cos(theta))*100
                ax.plot(x,y,color=c,lw=2,clip_on=True)
                if d<=D_MAX and rad<=.37:
                    hits.append((A,d,c))
                    ax.scatter(0,d*100,color=c,s=45,zorder=6)
                    if reveal:ax.text(2,d*100,f"{A} u",color=c,fontsize=9,va="center")
        if measurement:
            ax.plot([-2,3],[dm*100]*2,color=RED,lw=1.8)
            ax.annotate("",xy=(-3,dm*100),xytext=(-3,0),arrowprops=dict(arrowstyle="<->",color=RED))
        ax.grid(alpha=.15)
        spec.clear();spec.set_title("Detektorsignale (schematisch)",fontsize=10)
        spec.set(xlim=(0,65),ylim=(0,1.15),xlabel=r"$d$ / cm",ylabel="Signal (rel.)")
        spec.set_yticks([])
        for A,d,c in hits:
            spec.vlines(d*100,0,1,color=c,lw=2.5)
            if reveal:spec.text(d*100,1.03,str(A),ha="center",color=c,fontsize=9)
        if measurement:spec.axvline(dm*100,color=RED,ls="--")
        for a in [ax,spec]:
            for axis in (a.xaxis,a.yaxis):
                axis.set_major_locator(MaxNLocator(5))
                axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,1)))
        spec.set_yticks([])
        mass=inferred_mass(dm,q,v,ba)
        status.set_text(f"{len(hits)} Detektorsignale | "+r"$v_\mathrm{selektiert}$ = "+sci(v)+" m/s")
        rows=[r"$v_\mathrm{selektiert}$ = "+sci(v)+" m/s",
              r"$d_\mathrm{m}$ = "+de(dm*100,1)+" cm",
              r"$m_\mathrm{m}$ = "+sci(mass)+" kg",
              r"$m_\mathrm{m}$ = "+de(mass/U_ATOM,2)+" u",
              "Messwerte: "+str(len(state["rows"]))]
        if not ideal:rows.append("Filter: endliche Spaltbreite;\nAblenkung idealisiert mit Selektionsgeschw.")
        else:rows.append("Gemisch mit ausreichend breitem\nGeschwindigkeitsspektrum angenommen.")
        read.set_text("\n".join(rows))
        fig.canvas.draw_idle()
    def change(_=None):draw()
    def click(event):
        if event.inaxes==spec and event.xdata is not None:sliders[4].set_val(np.clip(round(event.xdata,1),1,65))
        elif event.inaxes==ax and event.xdata is not None and abs(event.xdata)<5 and event.ydata is not None:
            sliders[4].set_val(np.clip(round(event.ydata,1),1,65))
    def capture(_):
        ef,bf,ba,ub,dm,q=params();v=ef/bf
        mass=inferred_mass(dm,q,v,ba)
        state["rows"].append([ef,bf,ba,ub,q,v,dm,mass,mass/U_ATOM])
        note.set_text("Messwert aufgenommen. Messlinie am Detektorsignal ausrichten.");draw()
    def voltage(_):
        ef,bf,ba,ub,dm,q=params()
        m=GROUPS[group.value_selected][0]*U_ATOM
        target=required_voltage(m,q,ef/bf)
        if 100<=target<=5000:
            sliders[3].set_val(target)
            note.set_text("Passende Beschleunigungsspannung für erstes Isotop eingestellt.")
        else:note.set_text("Benötigte Spannung außerhalb des Einstellbereichs.")
        fig.canvas.draw_idle()
    def save_csv(_):
        if not state["rows"]:note.set_text("Noch keine Messwerte.");fig.canvas.draw_idle();return
        try:
            from tkinter import Tk,filedialog
            root=Tk();root.withdraw()
            try:name=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")])
            finally:root.destroy()
            if name:
                with open(name,"w",newline="",encoding="utf-8-sig") as f:
                    w=csv.writer(f,delimiter=";")
                    w.writerow(["E / (V/m)","B_F / T","B_A / T","U_B / V","q / C","v / (m/s)","d_m / m","m / kg","m / u"])
                    w.writerows([[format(v,".10g").replace(".",",") for v in row] for row in state["rows"]])
                note.set_text("CSV gespeichert.")
        except Exception as exc:note.set_text("CSV-Export nicht möglich: "+str(exc))
        fig.canvas.draw_idle()
    def restore(_):
        state["busy"]=True
        for s in sliders:s.reset()
        group.set_active(0);charge.set_active(0);mode.set_active(0)
        for i,(a,b) in enumerate(zip(checks.get_status(),[True,True,True])):
            if a!=b:checks.set_active(i)
        state["rows"].clear();state["busy"]=False;note.set_text("");draw()
    for s in sliders:s.on_changed(change)
    for w in [group,charge,mode,checks]:w.on_clicked(change)
    record.on_clicked(capture);reset.on_clicked(restore);match.on_clicked(voltage);save.on_clicked(save_csv)
    fig.canvas.mpl_connect("button_press_event",click)
    note.set_text("Messlinie per Mausklick auf Detektor oder Signalspektrum positionieren. Isotopenmassen näherungsweise ganzzahlig.")
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
