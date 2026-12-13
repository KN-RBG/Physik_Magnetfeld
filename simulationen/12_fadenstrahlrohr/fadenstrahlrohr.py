"""Fadenstrahlrohr und spezifische Elektronenladung – Kursstufe.
Python 3, numpy und matplotlib. Start mit --test für Modelltests.
Didaktisches Modell, keine Nachbildung eines bestimmten Herstellers.
"""
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

E=1.602176634e-19
ME=9.1093837139e-31
MU0=4*np.pi*1e-7
N=130
R=.15
BULB=.09
START=np.array([0.,-.055])
GREEN="#24975b"
BLUE="#2676b9"
RED="#c74a42"

def field(I,N=N,R=R):
    return MU0*(4/5)**1.5*N*I/R

def radius(U,I):
    B=field(I)
    return np.sqrt(2*ME*U/E)/abs(B) if B else np.inf

def specific_charge(U,I,r):
    B=field(I)
    return 2*U/(B*r)**2 if B and r>0 else None

def beam(U,I):
    """Trajectory starts along +x; B>0 points toward viewer.
    For electrons, force initially points +y. Stop at glass boundary."""
    B=field(I)
    if not B:
        p=START+np.column_stack((np.linspace(0,2*BULB,1801),np.zeros(1801)))
    else:
        r=radius(U,I)
        theta=np.linspace(0,min(2*np.pi,3*BULB/r),1801)
        p=START+np.column_stack((r*np.sin(theta),np.sign(B)*2*r*np.sin(theta/2)**2))
        # For a small radius allow an entire orbit.
        if theta[-1]<2*np.pi and np.max(np.linalg.norm(p,axis=1))<BULB:
            theta=np.linspace(0,2*np.pi,1801)
            p=START+np.column_stack((r*np.sin(theta),np.sign(B)*2*r*np.sin(theta/2)**2))
    hits=np.flatnonzero(np.linalg.norm(p,axis=1)>=BULB)
    if len(hits):
        i=hits[0]
        if i>0:
            a,b=p[i-1],p[i]
            d=b-a
            A=np.dot(d,d); C=np.dot(a,a)-BULB**2; D=2*np.dot(a,d)
            t=(-D+np.sqrt(max(0,D*D-4*A*C)))/(2*A)
            p=np.vstack([p[:i],a+t*d])
        else:p=p[:1]
        return p,False
    return p,True

def de(v,d=3):
    return f"{v:.{d}f}".rstrip("0").rstrip(".").replace(".",",") if d else f"{v:.0f}"

def sci(v,d=3):
    if v==0:return "0"
    exp=int(np.floor(np.log10(abs(v))))
    mant=round(v/10**exp,d)
    if abs(mant)>=10:mant/=10;exp+=1
    return de(mant,d)+" · 10"+str(exp).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))

def tests():
    B=field(1.5)
    assert np.isclose(field(-1.5),-B)
    assert np.isclose(field(3),2*B)
    assert field(0)==0
    assert np.isclose(radius(200,2),radius(200,1)/2)
    assert np.isclose(radius(400,2),np.sqrt(2)*radius(200,2))
    assert np.isclose(specific_charge(200,2,radius(200,2)),E/ME)
    assert specific_charge(200,0,.03) is None
    assert np.isinf(radius(200,0))
    p,closed=beam(200,2)
    assert closed and np.allclose(p[-1],START,atol=1e-10)
    r=radius(200,2)
    assert np.allclose(np.linalg.norm(p-(START+[0,r]),axis=1),r)
    p,closed=beam(200,0)
    assert not closed and np.allclose(p[:,1],START[1])
    assert np.isclose(np.linalg.norm(p[-1]),BULB)
    assert not beam(200,-2)[1]
    print("13 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,value):return de(value,2)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Fadenstrahlrohr – Bestimmung der spezifischen Elektronenladung",fontsize=17,y=.975)
    ax=fig.add_axes([.045,.34,.49,.55])
    coil=fig.add_axes([.60,.65,.34,.23])
    graph=fig.add_axes([.61,.35,.32,.22])
    status=fig.text(.04,.915,"",fontsize=11,weight="bold")
    fig.text(.04,.275,"Versuchsparameter",weight="bold")
    controls=[]
    for i,(name,lo,hi,val,step) in enumerate([
        (r"Beschleunigung $U_\mathrm{B}$ / V",100,300,200,5),
        (r"Spulenstrom $I$ / A",-3,3,2,.05),
        (r"Gemessener Radius $r_\mathrm{m}$ / cm",.5,8,4,.1)]):
        yy=.235-i*.05
        fig.text(.04,yy+.012,name,fontsize=10,va="center")
        controls.append(GermanSlider(fig.add_axes([.245,yy,.22,.022]),"",lo,hi,valinit=val,valstep=step))
    fig.text(.53,.275,"Darstellung / Messung",weight="bold")
    checks=CheckButtons(fig.add_axes([.53,.125,.20,.13]),
                        ["Messskala","Radiusmesskreis","Magnetfeldsymbole","Sollwerte zeigen"],
                        [True,True,True,False])
    record=Button(fig.add_axes([.04,.045,.15,.043]),"Messwert aufnehmen")
    clear=Button(fig.add_axes([.205,.045,.12,.043]),"Messreihe löschen")
    export=Button(fig.add_axes([.34,.045,.12,.043]),"CSV speichern")
    reset=Button(fig.add_axes([.53,.045,.16,.043]),"Zurücksetzen")
    fig.text(.76,.275,"Messwerte",weight="bold")
    read=fig.text(.76,.25,"",va="top",fontsize=10,linespacing=1.5)
    notice=fig.text(.04,.016,"",fontsize=9,color="#43576a")
    data=[]
    state={"busy":False}

    def params():
        U,I,rm=[s.val for s in controls]
        return U,I,rm/100

    def draw(_=None):
        if state["busy"]:return
        U,I,rm=params()
        B=field(I);r=radius(U,I)
        p,closed=beam(U,I)
        grid,measure,field_on,solution=checks.get_status()
        ax.clear()
        ax.set_facecolor("#142c28")
        ax.add_patch(Circle((0,0),BULB*100,facecolor="#203b34",edgecolor="#849f99",lw=2))
        ax.set(xlim=(-10,10),ylim=(-10,10),aspect="equal",
               xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        ax.set_title("Fadenstrahlrohr – Blick entlang der Spulenachse",fontsize=11)
        ax.set_xticks(np.arange(-8,9,2));ax.set_yticks(np.arange(-8,9,2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,0)))
        if grid:
            for x in range(-8,9):
                half=np.sqrt(81-x*x)
                ax.plot([x,x],[-half,half],color="#66877c",alpha=.34,lw=.6)
                ax.plot([-half,half],[x,x],color="#66877c",alpha=.34,lw=.6)
        if field_on and B:
            for x in range(-6,7,3):
                for y in range(-6,7,3):
                    if x*x+y*y<64:
                        ax.text(x,y,"⊙" if B>0 else "⊗",color="#75a6cc",
                                ha="center",va="center",fontsize=13,alpha=.7)
        ax.add_patch(Rectangle((-2.5,-6),2.5,1,facecolor="#9da6ac",edgecolor="#d0d8dd"))
        ax.text(-3.1,-7.2,"Elektronenkanone",color="#e2ece9",fontsize=9,ha="left")
        ax.plot(p[:,0]*100,p[:,1]*100,color="#9aff87",lw=7,alpha=.12)
        ax.plot(p[:,0]*100,p[:,1]*100,color="#aaff97",lw=2)
        ax.scatter(*(p[0]*100),color="#e6ffcb",s=18,zorder=6)
        if not closed:ax.scatter(*(p[-1]*100),color="#ffae82",s=25,zorder=7)
        if measure and I:
            center=START+[0,np.sign(I)*rm]
            ax.add_patch(Circle(center*100,rm*100,fill=False,edgecolor="#f5c46b",ls="--",lw=1.5))
            ax.plot([center[0]*100,center[0]*100+rm*100],[center[1]*100]*2,color="#f5c46b",lw=1.5)
            ax.text((center[0]+rm/2)*100,center[1]*100+.5,r"$r_\mathrm{m}$",color="#f5c46b",ha="center")
        coil.clear();coil.set_title("Helmholtzspulenpaar – Seitenansicht",fontsize=11)
        coil.set(xlim=(-18,18),ylim=(-18,18),aspect="equal")
        coil.axis("off")
        for z in [-R*50,R*50]:
            for y in [-R*100,R*100]:
                coil.add_patch(Rectangle((z-1.6,y-2.2),3.2,4.4,color="#a96c37"))
            coil.plot([z,z],[-R*100,R*100],color="#c6a88f",ls=":",lw=1)
        coil.add_patch(Circle((0,0),BULB*100,fill=False,edgecolor="#809c9a"))
        if I:
            for y in [-5,0,5]:
                coil.annotate("",xy=(np.sign(I)*11,y),xytext=(-np.sign(I)*11,y),
                              arrowprops=dict(arrowstyle="->",color=BLUE,lw=1.6))
            coil.text(0,7,r"$B$",color=BLUE,ha="center")
        coil.annotate("",xy=(R*50,-17),xytext=(-R*50,-17),arrowprops=dict(arrowstyle="<->",color="#49576a"))
        coil.text(0,-15.8,r"$R$",ha="center")
        graph.clear();graph.set_title("Messreihe: Beschleunigungsspannung gegen " + r"$(Br_\mathrm{m})^2$",fontsize=10)
        graph.set_xlabel(r"$(Br_\mathrm{m})^2$ / (10⁻⁹ T² m²)",fontsize=9)
        graph.set_ylabel(r"$U_\mathrm{B}$ / V",fontsize=9);graph.grid(alpha=.22)
        graph.xaxis.set_major_locator(MaxNLocator(4));graph.yaxis.set_major_locator(MaxNLocator(4))
        for axis in (graph.xaxis,graph.yaxis):axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,2)))
        if data:
            xs=np.array([(row[2]*row[3])**2*1e9 for row in data]);ys=np.array([row[0] for row in data])
            graph.scatter(xs,ys,color=GREEN)
            xx=np.linspace(0,max(xs)*1.12,80)
            slope=np.dot(xs,ys)/np.dot(xs,xs)
            graph.plot(xx,slope*xx,color=GREEN,lw=1)
            graph.set_xlim(left=0);graph.set_ylim(bottom=0)
        else:graph.set(xlim=(0,5),ylim=(0,350))
        status.set_text("Geschlossene Kreisbahn" if closed else "Elektronenstrahl trifft die Glaswand")
        estimate=specific_charge(U,I,rm)
        lines=[r"$B$ = "+de(B*1000,3)+" mT",r"$r_\mathrm{m}$ = "+de(rm*100,1)+" cm",
               r"$e/m_\mathrm{e}$ (Messung):",
               sci(estimate)+" C/kg" if estimate is not None and closed else "– (keine geschlossene Bahn)",
               "Messpunkte: "+str(len(data))]
        if solution:
            lines += [r"$r$ (Modell) = "+(de(r*100,3)+" cm" if np.isfinite(r) else "–"),
                      "Referenz: "+sci(E/ME)+" C/kg"]
        read.set_text("\n".join(lines))
        fig.canvas.draw_idle()

    def changed(_):
        notice.set_text("");draw()
    def capture(_):
        U,I,rm=params()
        if not I or not beam(U,I)[1]:
            notice.set_text("Messung nicht aufgenommen: Es muss eine geschlossene Kreisbahn vorliegen.")
            fig.canvas.draw_idle();return
        data.append((U,I,field(I),rm,specific_charge(U,I,rm)))
        notice.set_text("Messwert aufgenommen. Den gelben Messkreis zuvor an die leuchtende Bahn anpassen.")
        draw()
    def erase(_):
        data.clear();notice.set_text("Messreihe gelöscht.");draw()
    def save(_):
        if not data:
            notice.set_text("Keine Messwerte vorhanden.");fig.canvas.draw_idle();return
        try:
            from tkinter import Tk,filedialog
            root=Tk();root.withdraw()
            try:name=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")])
            finally:root.destroy()
            if not name:return
            with open(name,"w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f,delimiter=";")
                w.writerow(["U_B / V","I / A","B / T","r_m / m","e/m_e / (C/kg)"])
                w.writerows([[format(v,".10g").replace(".",",") for v in row] for row in data])
            notice.set_text("CSV gespeichert.")
        except Exception as exc:notice.set_text("CSV-Export nicht möglich: "+str(exc))
        fig.canvas.draw_idle()
    def restore(_):
        state["busy"]=True
        for s in controls:s.reset()
        for i,(a,b) in enumerate(zip(checks.get_status(),[True,True,True,False])):
            if a!=b:checks.set_active(i)
        data.clear();state["busy"]=False;notice.set_text("");draw()
    for s in controls:s.on_changed(changed)
    checks.on_clicked(draw);record.on_clicked(capture);clear.on_clicked(erase)
    export.on_clicked(save);reset.on_clicked(restore)
    draw();plt.show()

if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
