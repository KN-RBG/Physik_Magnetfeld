"""Massenspektrometer nach Bainbridge – idealisiertes Modell für die Kursstufe.
Python 3, numpy, matplotlib. --test führt Modelltests aus.
Ionenquelle, Beschleunigung, Geschwindigkeitsfilter mit endlicher Blende, Ablenkmagnet.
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

def filter_path(m,q,U,Ef,Bf,v=None):
    if v is None:v=acceleration(U,m,q)
    t=np.linspace(0,8*FILTER_LENGTH/v,4001)
    p,u=crossed(t,q,m,Ef,Bf,v)
    bad=np.flatnonzero((p[:,0]>=FILTER_LENGTH)|(p[:,0]<-1e-10)|(abs(p[:,1])>=FILTER_GAP/2))
    if not len(bad):return p,False,u[-1]
    i=bad[0];lo=t[max(0,i-1)];hi=t[i]
    for _ in range(35):
        mid=(lo+hi)/2
        a,_=crossed(mid,q,m,Ef,Bf,v)
        if a[0]>=FILTER_LENGTH or a[0]<-1e-10 or abs(a[1])>=FILTER_GAP/2:hi=mid
        else:lo=mid
    a,b=crossed(hi,q,m,Ef,Bf,v)
    p=np.vstack((p[:i],a))
    passed=bool(a[0]>=FILTER_LENGTH-1e-9 and abs(a[1])<=APERTURE and b[0]>0)
    return p,passed,b

def analyser(m,q,B,y0,u):
    """Positive ions, analyser field into page. Stop at first return to x=0."""
    ux,uy=u
    w=abs(q*B/m)
    phi=np.linspace(0,np.pi-2*np.arctan2(uy,ux),601)
    x=(ux*np.sin(phi)+uy*(np.cos(phi)-1))/w
    y=y0+(ux*(1-np.cos(phi))+uy*np.sin(phi))/w
    x[-1]=0.
    p=np.column_stack((x,y))
    valid=bool(0<y[-1]<=D_MAX and np.max(x)<=.37 and np.min(y)>=-.02 and np.max(y)<=D_MAX)
    return p,valid,y[-1]

def spectrum_limits(hits,auto=True):
    """Detector coordinates in cm; display only, no change to physical hits."""
    if not auto or not hits:return 0.,65.
    ds=[100*d for _,d,_ in hits]
    lo,hi=min(ds),max(ds)
    width=min(65.,max(4.,1.4*(hi-lo)))
    left=max(0.,min((lo+hi-width)/2,65.-width))
    return left,left+width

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
    for ef in [500,1500]:
        p,_,u=filter_path(m,q,required_voltage(m,q,v),ef,Bf)
        assert np.max(np.abs(p[:,1]))>1e-5
        assert np.sign(p[1,1])==np.sign(ef-v*Bf)
    p,ok,d=analyser(m,q,B,0,[v,0])
    assert np.isclose(d,2*radius(m,q,v,B))
    p,ok,d=analyser(m,q,B,.001,[v,.1*v])
    assert np.isclose(d,.001+2*m*v/(q*B))
    assert spectrum_limits([],True)==(0.,65.)
    assert spectrum_limits([(20,.57,"green")],False)==(0.,65.)
    assert np.allclose(spectrum_limits([(20,.57,"green")]),(55.,59.))
    lo,hi=spectrum_limits([(20,.57,"green"),(21,.59,"blue")])
    assert lo<57 and hi>59 and hi-lo<10
    assert np.allclose(spectrum_limits([(20,.65,"green")]),(61.,65.))
    print("21 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,value):return de(value,2)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Massenspektrometer – Geschwindigkeitsselektion und Isotopentrennung",fontsize=17,y=.98)
    ax=fig.add_axes([.045,.39,.39,.49])
    zoom=fig.add_axes([.43,.57,.24,.27])
    detail=fig.text(.43,.51,"",fontsize=9,va="top",linespacing=1.3)
    spec=fig.add_axes([.73,.67,.24,.19])
    read=fig.text(.73,.61,"",fontsize=10,va="top",linespacing=1.4)
    status=fig.text(.045,.92,"",fontsize=11,weight="bold")
    fig.text(.04,.31,"Probe und Ladung",weight="bold")
    group=RadioButtons(fig.add_axes([.04,.15,.17,.14]),list(GROUPS))
    charge=RadioButtons(fig.add_axes([.04,.08,.17,.06]),["Einfach positiv","Zweifach positiv"])
    fig.text(.24,.31,"Parameter",weight="bold")
    sliders=[]
    for i,(label,lo,hi,val,step) in enumerate([
        (r"Wien-Filter $E_y$ / (V/m)",200,2000,1000,25),
        (r"Wien-Filter $B_\mathrm{F}$ / mT",5,25,10,.5),
        (r"Ablenkmagnet $B_\mathrm{A}$ / mT",100,500,200,5),
        (r"Beschleunigung $U_\mathrm{B}$ / V",100,5000,1000,25),
        (r"Messabstand $d_\mathrm{m}$ / cm",1,65,21,.1)]):
        yy=.27-i*.042
        fig.text(.24,yy+.01,label,fontsize=9,va="center")
        sliders.append(GermanSlider(fig.add_axes([.44,yy,.18,.021]),"",lo,hi,valinit=val,valstep=step))
    fig.text(.69,.31,"Betriebsart",weight="bold")
    mode=RadioButtons(fig.add_axes([.69,.22,.28,.075]),["Feste Beschleunigungsspannung","Gemisch mit Geschwindigkeitsstreuung"])
    checks=CheckButtons(fig.add_axes([.69,.09,.28,.115]),["Massenzahlen einblenden","Magnetfeldsymbole","Messlinie","Detektor: Auto-Zoom"],[True,True,True,True])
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
        spread=mode.value_selected.startswith("Gemisch")
        reveal,field,measurement,auto_zoom=checks.get_status()
        masses=GROUPS[group.value_selected]
        ax.clear()
        ax.set(xlim=(-26,39),ylim=(-12,70),aspect="equal",xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        ax.set_title("Ionenquelle, Geschwindigkeitsfilter und Ablenkmagnet",fontsize=11)
        ax.add_patch(Rectangle((-25,-2),5,4,facecolor="#9daab5"))
        ax.text(-22.5,-4,"Quelle",ha="center",va="top",fontsize=8)
        ax.add_patch(Rectangle((-19,-2),9,4,facecolor="#edf1f4",edgecolor="#aab5bf"))
        ax.annotate("Beschleunigung",xy=(-14.5,-2),xytext=(-14.5,-8.5),ha="center",va="top",fontsize=8,arrowprops=dict(arrowstyle="-",color="#718096",lw=.7))
        ax.add_patch(Rectangle((-10,-2),10,4,facecolor="#edf4fa",edgecolor="none"))
        for y in [-2,2]:ax.plot([-10,0],[y,y],color="#718096",lw=3)
        ax.text(-5,-4,"Wien-Filter",ha="center",va="top",fontsize=8)
        ax.plot([0,0],[0,65],color="#536478",lw=3)
        ax.text(-1,66,"Detektor",ha="right",fontsize=10)
        ax.add_patch(Rectangle((0,-2),37,67,facecolor="#eef4fa",edgecolor="#bdcbd6",zorder=-5))
        if field:
            for x in range(5,37,8):
                for y in range(5,65,8):ax.text(x,y,"⊗",color=BLUE,alpha=.45,ha="center",va="center")
            ax.text(35,67,r"$B_\mathrm{A}$",color=BLUE,ha="right")
        zoom.clear()
        zoom.set_title("Wien-Filter – vergrößerte Ansicht",fontsize=10)
        zoom.set(xlim=(0,10),ylim=(-2.2,2.2),xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        zoom.grid(alpha=.2)
        for y in [-2,2]:zoom.axhline(y,color="#718096",lw=3)
        for lo,hi in [(-2,-APERTURE*100),(APERTURE*100,2)]:
            zoom.plot([10,10],[lo,hi],color="#536478",lw=4)
            ax.plot([0,0],[lo,hi],color="#536478",lw=3)
        if field:
            for x in [2,5,8]:
                zoom.annotate("",xy=(x,1.7),xytext=(x,-1.7),arrowprops=dict(arrowstyle="->",color="#8853ad",alpha=.4))
                for y in [-1,0,1]:zoom.text(x,y,"⊙",color=BLUE,alpha=.5,ha="center",va="center")
        hits=[];results=[];passed_count=0;total=0
        for i,A in enumerate(masses):
            m=A*U_ATOM;c=COLORS[i]
            v0=acceleration(ub,m,q)
            # Fixed source distribution, independent of both filter fields.
            speeds=v0*np.linspace(.5,1.5,31) if spread else [v0]
            accepted=0
            for speed in speeds:
                total+=1
                path,passed,u=filter_path(m,q,ub,ef,bf,v=speed)
                zoom.plot(path[:,0]*100,path[:,1]*100,color=c,lw=1.3 if passed or not spread else .6,alpha=1 if passed or not spread else .23)
                ax.plot(path[:,0]*100-10,path[:,1]*100,color=c,lw=1.3 if passed or not spread else .6,alpha=1 if passed or not spread else .23)
                if not passed:
                    zoom.scatter(*(path[-1]*100),marker="x",color=RED,s=16,alpha=.65)
                    continue
                accepted+=1;passed_count+=1
                trajectory,valid,d=analyser(m,q,ba,path[-1,1],u)
                ax.plot(*(trajectory*100).T,color=c,lw=1.6,clip_on=True)
                if valid:
                    hits.append((A,d,c))
                    ax.scatter(0,d*100,color=c,s=28,zorder=6)
            ax.plot([-25,-10],[0,0],color=c,lw=1.2,alpha=.7)
            results.append((str(A)+" u" if reveal else "Ion "+str(i+1))+": "+sci(v0)+" m/s; "+str(accepted)+"/"+str(len(speeds))+" durch")
        detail.set_text("\n".join(results))
        if reveal:
            labels=[]
            for A in masses:
                ds=[d for a,d,c in hits if a==A]
                if ds:labels.append((100*float(np.mean(ds)),A,COLORS[masses.index(A)]))
            labels.sort()
            if labels:
                # Allocate separate vertical label slots, constrained to the plot.
                ys=[labels[0][0]]
                for y,_,_ in labels[1:]:ys.append(max(y,ys[-1]+4.5))
                shift=max(0.,ys[-1]-62.)
                ys=[y-shift for y in ys]
                for (y,A,c),label_y in zip(labels,ys):
                    ax.annotate(f"{A} u",xy=(0,y),xytext=(-10,label_y),
                                ha="right",va="center",fontsize=8,color=c,
                                arrowprops=dict(arrowstyle="-",color=c,lw=.8))
        if measurement:
            ax.plot([-2,3],[dm*100]*2,color=RED,lw=1.8)
            ax.annotate("",xy=(-5,dm*100),xytext=(-5,0),arrowprops=dict(arrowstyle="<->",color=RED))
        ax.grid(alpha=.15)
        spec.clear()
        spec.set_title("Detektorsignale – "+("Auto-Zoom" if auto_zoom and hits else "Gesamtskala"),fontsize=10)
        left,right=spectrum_limits(hits,auto_zoom)
        spec.set(xlim=(left,right),ylim=(0,1.52 if reveal else 1.15),xlabel=r"$d$ / cm",ylabel="Signal (rel.)")
        spec.set_yticks([])
        for A,d,c in hits:
            spec.vlines(d*100,0,1,color=c,lw=2)
        if reveal:
            labels=[]
            for A in masses:
                ds=[100*d for a,d,c in hits if a==A]
                if ds:labels.append((float(np.mean(ds)),A,COLORS[masses.index(A)],len(ds)))
            # Separate labels into rows when their horizontal positions are close.
            occupied=[-np.inf]*3
            for x,A,c,count in sorted(labels):
                row=next((i for i,last in enumerate(occupied) if x-last>.27*(right-left)),int(np.argmin(occupied)))
                occupied[row]=x
                y=1.07+row*.16
                tx=float(np.clip(x,left+.14*(right-left),right-.14*(right-left)))
                label=str(A)+" u"
                if count==1:label+="\n"+de(x,2)+" cm"
                spec.annotate(label,xy=(x,1),xytext=(tx,y),ha="center",va="bottom",fontsize=8,color=c,arrowprops=dict(arrowstyle="-",color=c,lw=.6))
        if measurement:
            if left<=dm*100<=right:spec.axvline(dm*100,color=RED,ls="--")
            else:spec.text(.02,.04,"Messlinie außerhalb des Ausschnitts",transform=spec.transAxes,fontsize=8,color=RED)
        if not hits:spec.text(.5,.5,"Keine Detektortreffer",transform=spec.transAxes,ha="center",color="#536478",fontsize=9)
        for a in [ax,zoom,spec]:
            for axis in (a.xaxis,a.yaxis):
                axis.set_major_locator(MaxNLocator(5))
                axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,1)))
        spec.set_yticks([])
        mass=inferred_mass(dm,q,v,ba)
        status.set_text(f"{passed_count}/{total} Ionen durchgelassen · {len(hits)} Detektortreffer | "+r"$v_\mathrm{selektiert}$ = "+sci(v)+" m/s")
        rows=[r"$v_\mathrm{selektiert}$ = "+sci(v)+" m/s",
              r"$d_\mathrm{m}$ = "+de(dm*100,1)+" cm",
              r"$m_\mathrm{m}$ (ideal) = "+sci(mass)+" kg",
              r"$m_\mathrm{m}$ = "+de(mass/U_ATOM,2)+" u",
              "Messwerte: "+str(len(state["rows"]))]
        rows.append("Massenmessung mit idealem $v=E/B_\\mathrm{F}$;\nbei schrägem Austritt näherungsweise.")
        if spread:rows.append("Quellgeschwindigkeiten: 50–150 % von $v_0$.")
        state["hits"]=hits
        read.set_text("\n".join(rows))
        fig.canvas.draw_idle()
    def change(_=None):draw()
    def click(event):
        if event.inaxes==spec and event.xdata is not None:sliders[4].set_val(np.clip(round(event.xdata,1),1,65))
        elif event.inaxes==ax and event.xdata is not None and abs(event.xdata)<5 and event.ydata is not None:
            sliders[4].set_val(np.clip(round(event.ydata,1),1,65))
    def capture(_):
        ef,bf,ba,ub,dm,q=params();v=ef/bf
        if not state.get("hits"):
            note.set_text("Keine Detektortreffer – Messung nicht möglich.");fig.canvas.draw_idle();return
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
        for i,(a,b) in enumerate(zip(checks.get_status(),[True,True,True,True])):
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
