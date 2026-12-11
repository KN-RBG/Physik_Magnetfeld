"""Magnetfelder und Feldlinien – Physik Kursstufe.
Start: python magnetfelder.py; benötigt numpy und matplotlib.
Koordinaten in m, B in T. Magnet: idealisiertes Dipolmodell außerhalb des Körpers.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button
from matplotlib.patches import Rectangle, Circle

MU0 = 4*np.pi*1e-7
MODES = ["Stabmagnet", "Zwei Magnete", "Gerader Leiter", "Parallele Leiter", "Leiterschleife", "Spule"]

def wire(x,y,x0,y0,I):
    dx,dy=x-x0,y-y0
    r2=dx*dx+dy*dy
    r2=np.where(r2<0.035**2,np.nan,r2)
    return -MU0*I*dy/(2*np.pi*r2), MU0*I*dx/(2*np.pi*r2)

def dipole(x,y,x0,m):
    dx=x-x0
    r2=dx*dx+y*y
    r2=np.where((abs(dx)<.32)&(abs(y)<.13),np.nan,r2)
    return MU0/(4*np.pi)*m*(3*dx*dx-r2)/r2**2.5, MU0/(4*np.pi)*m*3*dx*y/r2**2.5

def loop(x,y,x0,I,R=.36):
    # Achse x, Schnittebene z=0. Kreisstrom per Biot-Savart-Quadratur.
    bx=np.zeros_like(x,dtype=float); by=np.zeros_like(y,dtype=float)
    n=100
    for t in np.arange(n)*2*np.pi/n:
        c,s=np.cos(t),np.sin(t)
        dx=x-x0; dy=y-R*c; dz=-R*s
        r2=dx*dx+dy*dy+dz*dz
        f=MU0*I/(4*np.pi)*(2*np.pi/n)/np.maximum(r2,1e-15)**1.5
        bx+=f*(-R*s*dz-R*c*dy)
        by+=f*R*c*dx
    mask=(x-x0)**2+(abs(y)-R)**2<.025**2
    return np.where(mask,np.nan,bx),np.where(mask,np.nan,by)

def components(mode,x,y,I,ratio,d,N):
    x,y=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float))
    if mode==MODES[0]: return [dipole(x,y,0,I*.2)]
    if mode==MODES[1]: return [dipole(x,y,-d/2,I*.2),dipole(x,y,d/2,I*.2*ratio)]
    if mode==MODES[2]: return [wire(x,y,0,0,I)]
    if mode==MODES[3]: return [wire(x,y,-d/2,0,I),wire(x,y,d/2,0,I*ratio)]
    if mode==MODES[4]: return [loop(x,y,0,I)]
    return [loop(x,y,z,I) for z in np.linspace(-d/2,d/2,int(N))]

def total(parts):
    return np.sum([a for a,b in parts],axis=0),np.sum([b for a,b in parts],axis=0)

def self_test():
    a,b=wire(np.array(1.),np.array(0.),0,0,2)
    assert np.isclose(a,0) and np.isclose(b,MU0/np.pi)
    a,b=loop(np.array(0.),np.array(0.),0,2)
    assert np.isclose(a,MU0*2/(2*.36)) and abs(b)<1e-15
    a,b=dipole(np.array(1.),np.array(0.),0,1)
    assert np.isclose(a,2e-7) and b==0
    a,b=total(components(MODES[3],0,0,2,1,1,8))
    assert abs(a)+abs(b)<1e-15
    a,b=loop(np.array(.2),np.array(.1),0,1)
    c,e=loop(np.array(.2),np.array(.1),0,-1)
    assert np.allclose([a,b],[-c,-e],rtol=1e-9,atol=1e-15)
    print("5 Modelltests bestanden")

def main():
    fig,ax=plt.subplots(figsize=(12,8))
    fig.subplots_adjust(left=.29,bottom=.30,right=.96,top=.90)
    fig.suptitle("Magnetfelder und Feldlinien – Kursstufe",fontsize=17)
    grid=np.linspace(-1.6,1.6,81); X,Y=np.meshgrid(grid,grid)
    radio=RadioButtons(fig.add_axes([.02,.52,.24,.34]),MODES)
    checks=CheckButtons(fig.add_axes([.02,.30,.24,.19]),["Feldlinien","Feldvektoren","Einzelfelder","Kompass"],[True,False,False,True])
    I=Slider(fig.add_axes([.31,.23,.59,.025]),"I / A bzw. Magnetstärke",-5,5,valinit=2)
    ratio=Slider(fig.add_axes([.31,.18,.59,.025]),"Quelle 2 / Quelle 1",-1,1,valinit=1)
    dist=Slider(fig.add_axes([.31,.13,.59,.025]),"Abstand / Länge (m)",.75,2,valinit=1.2)
    turns=Slider(fig.add_axes([.31,.08,.59,.025]),"Windungen",2,20,valinit=8,valstep=1)
    reset=Button(fig.add_axes([.04,.10,.17,.055]),"Zurücksetzen")
    probe=[.8,.65]
    def args(): return radio.value_selected,I.val,ratio.val,dist.val,int(turns.val)
    def draw():
        mode,i,k,d,n=args()
        parts=components(mode,X,Y,i,k,d,n); bx,by=total(parts)
        mag=np.hypot(bx,by); valid=np.isfinite(mag)&(mag>1e-18)
        ax.clear()
        lines,vectors,individual,compass=checks.get_status()
        if lines and valid.any():
            ax.streamplot(grid,grid,np.ma.masked_invalid(bx),np.ma.masked_invalid(by),density=1.4,color="#245d9b",linewidth=1,arrowsize=.9)
        if individual and len(parts)>1:
            for j,(a,b) in enumerate(parts):
                if np.any(np.isfinite(a)&(np.hypot(a,b)>1e-18)):
                    ax.streamplot(grid,grid,np.ma.masked_invalid(a),np.ma.masked_invalid(b),density=.65,color=["#cb7330","#44966b"][j%2],linewidth=.65,arrowsize=.65)
        if vectors:
            sl=(slice(None,None,5),slice(None,None,5))
            norm=np.where(valid,mag,np.nan)
            ax.quiver(X[sl],Y[sl],(bx/norm)[sl],(by/norm)[sl],color="#555555",scale=35)
        if mode in MODES[:2]:
            for x0,j in ([(0,i)] if mode==MODES[0] else [(-d/2,i),(d/2,i*k)]):
                for left in [True,False]:
                    north=(not left)==(j>=0)
                    ax.add_patch(Rectangle((x0-.32 if left else x0,-.13),.32,.26,color=("#cf4444" if north else "#437bc1") if j else "#888",zorder=5))
                    ax.text(x0+(-.16 if left else .16),0,("N" if north else "S") if j else "–",ha="center",va="center",color="white",zorder=6)
        else:
            if mode==MODES[2]: points=[(0,0,i)]
            elif mode==MODES[3]: points=[(-d/2,0,i),(d/2,0,i*k)]
            else: points=[(z,y,i*np.sign(y)) for z in ([0] if mode==MODES[4] else np.linspace(-d/2,d/2,n)) for y in [-.36,.36]]
            for x0,y0,j in points:
                rad=.04 if mode in MODES[2:4] else .025
                ax.add_patch(Circle((x0,y0),rad,facecolor="white",edgecolor="#222",zorder=5))
                ax.text(x0,y0,"•" if j>0 else "×" if j<0 else "–",ha="center",va="center",fontsize=10,zorder=6)
        if compass:
            a,b=total(components(mode,probe[0],probe[1],i,k,d,n)); length=np.hypot(a,b)
            ax.add_patch(Circle(probe,.13,fill=False,color="#555",zorder=7))
            if np.isfinite(length) and length>1e-18:
                dx,dy=.12*a/length,.12*b/length
                ax.plot([probe[0]-dx,probe[0]],[probe[1]-dy,probe[1]],color="#437bc1",lw=3,zorder=8)
                ax.annotate("",xy=(probe[0]+dx,probe[1]+dy),xytext=probe,arrowprops=dict(arrowstyle="-|>",color="#cf4444",lw=2),zorder=9)
                label=f"B = {length*1e6:.3g} µT"
            else: label="B = 0 / nicht definiert"
            ax.text(.02,.98,label,transform=ax.transAxes,va="top")
        ax.set(xlim=(-1.6,1.6),ylim=(-1.6,1.6),aspect="equal",xlabel="x / m",ylabel="y / m")
        ax.set_title(("Querschnitt senkrecht zum Leiter" if mode in MODES[2:4] else "Längsschnitt / Symmetrieebene")+" – Klick versetzt Kompass")
        ax.grid(alpha=.15)
        fig.canvas.draw_idle()
    def click(event):
        if event.inaxes==ax and event.xdata is not None:
            probe[:]=[event.xdata,event.ydata]; draw()
    def clear(event):
        I.reset(); ratio.reset(); dist.reset(); turns.reset(); radio.set_active(0); probe[:]=[.8,.65]; draw()
    for slider in [I,ratio,dist,turns]: slider.on_changed(lambda _:draw())
    radio.on_clicked(lambda _:draw()); checks.on_clicked(lambda _:draw())
    reset.on_clicked(clear); fig.canvas.mpl_connect("button_press_event",click)
    draw(); plt.show()

if __name__=="__main__":
    import sys
    if "--test" in sys.argv: self_test()
    else: main()
