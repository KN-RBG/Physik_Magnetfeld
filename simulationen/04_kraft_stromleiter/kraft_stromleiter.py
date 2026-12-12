"""Kraft auf einen stromdurchflossenen Leiter im homogenen Magnetfeld.
Start: python kraft_stromleiter.py (numpy, matplotlib).
Modelltests: python kraft_stromleiter.py --test
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button
from matplotlib.ticker import FuncFormatter

def de(x, digits=3):
    if abs(x)<0.5*10**(-digits):
        x=0
    return f"{x:.{digits}f}".rstrip("0").rstrip(".").replace(".",",")

def sine(alpha):
    return np.where((np.asarray(alpha)==0)|(np.asarray(alpha)==180),0.,np.sin(np.deg2rad(alpha)))

def magnitude(B,I,l,alpha):
    return np.asarray(B)*np.abs(I)*np.asarray(l)*sine(alpha)

def vectors(B,I,l,alpha):
    a=np.deg2rad(alpha)
    # alpha is the angle between +x (reference current direction) and B.
    # Actual current direction reverses for negative I.
    L=np.array([l*np.sign(I),0.,0.])
    field=np.array([B*np.cos(a),B*sine(alpha),0.])
    F=abs(I)*np.cross(L,field)
    return L,field,F

def test():
    assert np.isclose(magnitude(.1,2,.1,90),.02)
    assert np.isclose(magnitude(.1,2,.1,30),.01)
    assert magnitude(.1,2,.1,0)==0
    assert magnitude(.1,2,.1,180)==0
    assert magnitude(.1,0,.1,90)==0
    assert np.allclose(vectors(.1,2,.1,90)[2],[0,0,.02])
    assert np.allclose(vectors(.1,-2,.1,90)[2],[0,0,-.02])
    assert np.isclose(magnitude(.2,2,.1,90),2*magnitude(.1,2,.1,90))
    print("8 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,val):
        return de(val)

def main():
    fig=plt.figure(figsize=(15,9))
    fig.suptitle("Kraft auf einen stromdurchflossenen Leiter – Kursstufe",fontsize=18,y=.975)
    # Separate rows: status, plots, controls, footer.
    ax=fig.add_axes([.055,.405,.45,.43],projection="3d")
    graph=fig.add_axes([.60,.445,.35,.365])
    status=fig.text(.055,.907,"",fontsize=13,weight="bold")
    fig.text(.055,.865,"Homogenes Magnetfeld und Leiterabschnitt",fontsize=11,weight="bold")
    fig.text(.60,.865,"Quantitative Untersuchung",fontsize=11,weight="bold")
    fig.text(.055,.35,"Darstellung",weight="bold")
    fig.text(.40,.35,"Versuchsparameter",weight="bold")
    fig.text(.79,.35,"Diagramm",weight="bold")
    checks=CheckButtons(fig.add_axes([.055,.13,.245,.18]),
                         ["Homogenes Magnetfeld","Technische Stromrichtung","Kraftvektor","Winkel $\\alpha$"],
                         [True,True,True,True])
    specs=[("$B$ / mT",0,200,100,5),("$I$ / A",-10,10,2,.1),
           ("$l$ / cm",1,30,10,.5),("$\\alpha$ / °",0,180,90,1)]
    sliders=[]
    for j,(name,lo,hi,start,step) in enumerate(specs):
        y=.292-j*.052
        fig.text(.335,y+.013,name,va="center",fontsize=11)
        sliders.append(GermanSlider(fig.add_axes([.43,y,.29,.025]),"",lo,hi,valinit=start,valstep=step))
    plotnames=["Kraft gegen $B$","Kraft gegen $I$","Kraft gegen $l$","Kraft gegen $\\alpha$"]
    plots=RadioButtons(fig.add_axes([.79,.135,.17,.18]),plotnames,active=3)
    reset=Button(fig.add_axes([.79,.065,.17,.043]),"Zurücksetzen")
    fig.text(.055,.065,r"$F=B\,|I|\,l\,\sin\alpha$",fontsize=17)
    footer=fig.text(.055,.019,"",fontsize=10)
    busy=False
    def draw(_=None):
        if busy:return
        bm,i,lc,a=[s.val for s in sliders]
        B,l=bm/1000,lc/100
        L,bvec,F=vectors(B,i,l,a)
        f=float(magnitude(B,i,l,a))
        field_on,current_on,force_on,angle_on=checks.get_status()
        elev,azim=ax.elev,ax.azim
        ax.clear();ax.view_init(elev=elev,azim=azim)
        # Draw the conductor along x; length scaled to a fixed reference.
        half=lc/60
        ax.plot([-half,half],[0,0],[0,0],color="#a66b35",lw=8,solid_capstyle="round",label="Leiter")
        # A regular array of parallel arrows models the homogeneous field.
        if field_on and bm>0:
            direction=np.array([np.cos(np.deg2rad(a)),float(sine(a)),0.])
            length=.15+.32*bm/200
            for x in [-.65,-.325,0,.325,.65]:
                for y in [-.62,0,.62]:
                    for z in [-.53,.53]:
                        start=np.array([x,y,z])-direction*length/2
                        ax.quiver(*start,*(direction*length),color="#235fa8",alpha=.65,arrow_length_ratio=.23,linewidth=1.1)
            ax.quiver(0,0,0,*(direction*.85),color="#235fa8",linewidth=2.7,arrow_length_ratio=.14)
            ax.text(*(direction*.94),"$B$",color="#235fa8",fontsize=13)
        if current_on and i!=0:
            ax.quiver(0,0,0,np.sign(i)*(.22+.55*abs(i)/10),0,0,color="#23834a",linewidth=3,arrow_length_ratio=.16)
            ax.text(np.sign(i)*(.29+.55*abs(i)/10),0,.05,"$I$",color="#23834a",fontsize=13)
        if force_on and f>0:
            length=.14+.74*f/(.2*10*.3)
            z=np.sign(F[2])*length
            ax.quiver(0,0,0,0,0,z,color="#c93636",linewidth=3,arrow_length_ratio=.18)
            ax.text(.05,0,z+np.sign(z)*.08,"$F$",color="#c93636",fontsize=13)
        if angle_on and bm>0 and i!=0:
            # Show the angle to the actual technical current direction.
            start=0 if i>0 else np.pi
            end=np.deg2rad(a)
            theta=np.linspace(start,end,50)
            ax.plot(.34*np.cos(theta),.34*np.sin(theta),np.full_like(theta,.025),color="#78538d",lw=2)
            mid=(start+end)/2
            actual=a if i>0 else 180-a
            ax.text(.42*np.cos(mid),.42*np.sin(mid),.04,"$\\alpha$ = "+de(actual)+"°",color="#78538d",fontsize=10)
        ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),xlabel="$x$",ylabel="$y$",zlabel="$z$")
        ax.set_box_aspect((1,1,1))
        ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
        p=plotnames.index(plots.value_selected)
        lo,hi=[(0,200),(-10,10),(1,30),(0,180)][p]
        xs=np.linspace(lo,hi,361)
        ys=magnitude(xs/1000 if p==0 else B,xs if p==1 else i,
                     xs/100 if p==2 else l,xs if p==3 else a)*1000
        graph.clear();graph.plot(xs,ys,color="#c93636",lw=2.4)
        graph.plot([bm,i,lc,a][p],f*1000,"o",color="#c93636")
        graph.set(xlim=(lo,hi),ylim=(0,max(.1,float(np.max(ys))*1.13)),
                  xlabel=["$B$ / mT","$I$ / A","$l$ / cm","$\\alpha$ / °"][p],ylabel="$F$ / mN")
        for axis in (graph.xaxis,graph.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,2)))
        graph.grid(alpha=.22)
        direction="keine Kraft" if f==0 else "+$z$" if F[2]>0 else "−$z$"
        actual=a if i>=0 else 180-a
        status.set_text("Kraftbetrag: "+de(f*1000)+" mN     |     Richtung: "+direction+
                        "     |     Winkel zwischen Strom und Fel$d$: "+(de(actual)+"°" if i!=0 and bm>0 else "–"))
        footer.set_text("3D-Ansicht mit der Maus drehen. Regler $\\alpha$: Winkel zwischen +$x$ und $B$; bei negativem $I$ kehrt sich die Stromrichtung um. Pfeile qualitativ skaliert.")
        fig.canvas.draw_idle()
    def restore(_):
        nonlocal busy
        busy=True
        for s in sliders:s.reset()
        plots.set_active(3)
        for k,on in enumerate(checks.get_status()):
            if not on:checks.set_active(k)
        busy=False;ax.view_init(25,-55);draw()
    for s in sliders:s.on_changed(draw)
    checks.on_clicked(draw);plots.on_clicked(draw);reset.on_clicked(restore)
    draw();plt.show()

if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
