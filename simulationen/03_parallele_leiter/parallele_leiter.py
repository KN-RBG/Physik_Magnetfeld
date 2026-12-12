"""Kräfte zwischen parallelen Leitern – Kursstufe.
Start: python parallele_leiter.py. Benötigt numpy und matplotlib.
Modelltests: python parallele_leiter.py --test
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons, RadioButtons, Button
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.ticker import FuncFormatter

MU0=4*np.pi*1e-7
def de(x,n=3):
    return f"{x:.{n}f}".rstrip("0").rstrip(".").replace(".",",") or "0"
def force_per_length(i1,i2,d):
    """Positiv: Anziehung; negativ: Abstoßung."""
    return MU0*i1*i2/(2*np.pi*d)
def field(x,y,x0,i):
    dx=x-x0
    r2=np.maximum(dx*dx+y*y,1e-12)
    return -MU0*i*y/(2*np.pi*r2), MU0*i*dx/(2*np.pi*r2)
def flux(x,y,x0,i):
    return -MU0*i/(2*np.pi)*np.log(np.maximum(np.hypot(x-x0,y),.006))
def test():
    assert np.isclose(force_per_length(10,10,.1),2e-4)
    assert np.isclose(force_per_length(10,-10,.1),-2e-4)
    assert force_per_length(0,10,.1)==0
    assert np.isclose(force_per_length(10,10,.2),force_per_length(10,10,.1)/2)
    a,b=field(.1,0,0,10)
    assert a==0 and np.isclose(b,2e-5)
    print("5 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,val):
        return de(val)
def main():
    fig=plt.figure(figsize=(15,9))
    fig.suptitle("Kräfte zwischen parallelen Leitern – Kursstufe",fontsize=18,y=.98)
    ax=fig.add_axes([.08,.36,.48,.49])
    graph=fig.add_axes([.65,.47,.30,.36])
    sliders=[GermanSlider(fig.add_axes([.43,.25-j*.053,.29,.026]),label,lo,hi,valinit=start,valstep=step)
             for j,(label,lo,hi,start,step) in enumerate([("$I_1$ / A",-20,20,10,.5),("$I_2$ / A",-20,20,10,.5),("Abstand $d$ / cm",4,24,12,.5),("Leiterlänge $l$ / m",.1,2,1,.1)])]
    checks=CheckButtons(fig.add_axes([.035,.065,.26,.23]),["Resultierendes Magnetfeld","Einzelfelder","Kraftpfeile","Magnetfeld des jeweils\nanderen Leiters"],[True,False,True,True])
    plots=RadioButtons(fig.add_axes([.79,.115,.18,.19]),["Kraft gegen $I_1$","Kraft gegen $I_2$","Kraft gegen $d$","Kraft gegen $l$"],active=2)
    reset=Button(fig.add_axes([.79,.055,.18,.045]),"Zurücksetzen")
    status=fig.text(.08,.89,"",fontsize=12,weight="bold")
    note=fig.text(.65,.355,"",fontsize=10,va="top")
    fig.text(.035,.018,"⊙ / ⊗: technische Stromrichtung aus / in die Ebene. Elektronen bewegen sich entgegengesetzt.",fontsize=10)
    g=np.linspace(-.19,.19,151); X,Y=np.meshgrid(g,g)
    busy=[False]; dirty=[False]
    def contours(psi,color):
        flat=psi.ravel()
        if np.ptp(flat)<1e-18:return
        levels=np.unique(np.quantile(flat,np.linspace(.035,.965,17)))
        ax.contour(X,Y,psi,levels=levels,colors=[color],linewidths=.85)
    def arrow(x,y,dx,dy,color,label,offset=.009):
        if np.hypot(dx,dy)<1e-12:return
        ax.add_patch(FancyArrowPatch((x,y),(x+dx,y+dy),arrowstyle="-|>",mutation_scale=17,lw=2.3,color=color,zorder=8))
        ax.text(x+dx,y+dy+offset,label,color=color,ha="center",fontsize=11,zorder=9)
    def draw(_=None):
        if busy[0]:return
        i1,i2,dc,l=[s.val for s in sliders]; d=dc/100
        x1,x2=-d/2,d/2
        f=force_per_length(i1,i2,d)*l
        ax.clear()
        combined,individual,forces,foreign=checks.get_status()
        p1=flux(X,Y,x1,i1);p2=flux(X,Y,x2,i2)
        if combined:contours(p1+p2,"#245d9b")
        if individual:
            contours(p1,"#d18b32");contours(p2,"#29956a")
        for x,i,j in [(x1,i1,1),(x2,i2,2)]:
            ax.add_patch(Circle((x,0),.009,facecolor="white",edgecolor="#222",lw=1.5,zorder=6))
            ax.text(x,0,"⊙" if i>0 else "⊗" if i<0 else "–",ha="center",va="center",fontsize=13,zorder=7)
            ax.text(x,-.022,"Leiter "+str(j),ha="center",fontsize=10,zorder=7,bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=1))
        if forces and f!=0:
            length=.045*abs(f)/(abs(f)+.0001)+.018
            arrow(x1,0,np.sign(f)*length,0,"#c93636","$F_1$")
            arrow(x2,0,-np.sign(f)*length,0,"#c93636","$F_2$")
        if foreign:
            for x,other,i,j in [(x1,x2,i2,2),(x2,x1,i1,1)]:
                a,b=field(x,0,other,i)
                if i!=0:arrow(x,0,0,np.sign(b)*.045,"#235fa8",r"$B_"+str(j)+"$")
        ax.annotate("",xy=(x1,-.052),xytext=(x2,-.052),arrowprops=dict(arrowstyle="<->",color="#555"))
        ax.text(0,-.063,"$d$ = "+de(dc)+" cm",ha="center",color="#555",bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=1))
        ax.set(xlim=(-.19,.19),ylim=(-.19,.19),aspect="equal",xlabel="$x$ / cm",ylabel="$y$ / cm",title="Querschnitt senkrecht zu den Leitern")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:de(x*100,1)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:de(x*100,1)))
        ax.grid(alpha=.12)
        kind="Anziehung" if f>0 else "Abstoßung" if f<0 else "Keine magnetische Kraft"
        status.set_text(kind+"   |   Kraftbetrag je Leiter: "+de(abs(f)*1e6)+" µN   |   F/$l$ = "+de(abs(f/l)*1e6)+" µN/m")
        graph.clear(); p=["Kraft gegen $I_1$","Kraft gegen $I_2$","Kraft gegen $d$","Kraft gegen $l$"].index(plots.value_selected)
        xs=np.linspace(*[(-20,20),(-20,20),(4,24),(.1,2)][p],240)
        ys=force_per_length(xs if p==0 else i1,xs if p==1 else i2,xs/100 if p==2 else d)*(xs if p==3 else l)*1e6
        graph.plot(xs,ys,color="#c93636",lw=2)
        graph.plot([i1,i2,dc,l][p],f*1e6,"o",color="#c93636")
        graph.axhline(0,color="#777",lw=.8)
        graph.set(xlabel=["$I_1$ / A","$I_2$ / A","$d$ / cm","$l$ / m"][p],ylabel="$F$ / µN (mit Vorzeichen)")
        graph.xaxis.set_major_formatter(FuncFormatter(lambda x,p:de(x,2)))
        graph.yaxis.set_major_formatter(FuncFormatter(lambda x,p:de(x,2)))
        graph.grid(alpha=.25)
        note.set_text("$F$ > 0: Anziehung; $F$ < 0: Abstoßung\n"+r"$F=\frac{\mu_0 I_1 I_2 l}{2\pi d}$"+" (vorzeichenbehaftet)")
        fig.canvas.draw_idle()
    def change(_):dirty[0]=True
    def release(_):
        if dirty[0]:
            dirty[0]=False;draw()
    def restore(_):
        busy[0]=True
        for s in sliders:s.reset()
        plots.set_active(2)
        for j,(current,wanted) in enumerate(zip(checks.get_status(),[True,False,True,True])):
            if current!=wanted:checks.set_active(j)
        busy[0]=False;dirty[0]=False;draw()
    for s in sliders:s.on_changed(change)
    fig.canvas.mpl_connect("button_release_event",release)
    checks.on_clicked(draw);plots.on_clicked(draw);reset.on_clicked(restore)
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
