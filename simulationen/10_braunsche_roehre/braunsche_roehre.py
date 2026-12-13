"""Braun'sche Röhre – idealisierte Elektronenstrahlröhre, Kursstufe.
Start: python braunsche_roehre.py; numpy und matplotlib erforderlich.
Modelltests: python braunsche_roehre.py --test.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button, CheckButtons
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle, Circle

E=1.602176634e-19
M=9.1093837139e-31
D_ACC=.045
LX=.035
LY=.035
DX=.022
DY=.022
X1=.065
Y1=.115
SCREEN=.28
R=.065
TIME_WINDOW=2.

def de(x,k=3):
    return f"{x:.{k}f}".rstrip("0").rstrip(".").replace(".",",") if k else f"{x:.0f}"

def speed(U):
    return np.sqrt(2*E*U/M)

def displacement(z, start, length, gap, U, Ua):
    """Transverse displacement; U positive accelerates electron toward positive coordinate."""
    h=np.maximum(0,np.asarray(z)-start)
    s=np.minimum(h,length)
    return U/(2*Ua*gap)*(.5*s*s+s*np.maximum(0,h-length))

def spot(Ua,Ux,Uy):
    return (displacement(SCREEN,X1,LX,DX,Ux,Ua),
            displacement(SCREEN,Y1,LY,DY,Uy,Ua))

def voltages(t,mode,ux,uy,fx,fy,phase):
    t=np.asarray(t)
    if mode==0:return np.zeros_like(t)+ux,np.zeros_like(t)+uy
    if mode==1:return np.zeros_like(t)+ux,uy*np.sin(2*np.pi*fy*t)
    return ux*np.sin(2*np.pi*fx*t),uy*np.sin(2*np.pi*fy*t+np.deg2rad(phase))

def beam(Ua,Ux,Uy):
    z=np.linspace(D_ACC,SCREEN,1201)
    z=np.unique(np.r_[z,X1,X1+LX,Y1,Y1+LY,SCREEN])
    x=displacement(z,X1,LX,DX,Ux,Ua)
    y=displacement(z,Y1,LY,DY,Uy,Ua)
    # Electrode apertures: detect earliest collision, including orthogonal edges.
    bad=((z>=X1)&(z<=X1+LX)&(np.abs(x)>=DX/2)) | ((z>=Y1)&(z<=Y1+LY)&(np.abs(y)>=DY/2))
    hits=np.flatnonzero(bad)
    if len(hits):
        i=hits[0];return z[:i+1],x[:i+1],y[:i+1],False
    return z,x,y,bool(np.hypot(x[-1],y[-1])<=R)

def test():
    assert np.isclose(.5*M*speed(1000)**2,E*1000)
    assert np.allclose(spot(1000,0,0),(0,0))
    assert np.isclose(spot(1000,40,0)[0],-spot(1000,-40,0)[0])
    assert np.isclose(spot(2000,40,0)[0],spot(1000,40,0)[0]/2)
    assert np.isclose(spot(1000,80,0)[0],2*spot(1000,40,0)[0])
    assert displacement(X1,X1,LX,DX,40,1000)==0
    assert np.isclose(displacement(X1+LX,X1,LX,DX,40,1000),40*LX**2/(4*1000*DX))
    assert np.allclose(voltages(0,0,20,30,1,1,90),(20,30))
    assert np.allclose(voltages(0,2,20,30,1,1,90),(0,30))
    assert beam(1000,0,0)[-1]
    assert not beam(200,400,0)[-1]
    print("11 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,value):return de(value,2)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Braun’sche Röhre – Kursstufe",fontsize=19,y=.98)
    side=fig.add_axes([.055,.46,.51,.37])
    front=fig.add_axes([.65,.46,.30,.37])
    spatial=fig.add_axes([.055,.44,.53,.42],projection="3d")
    spatial.set_visible(False)
    status=fig.text(.055,.91,"",fontsize=12,weight="bold")
    info=fig.text(.055,.39,"",fontsize=10)
    detail=fig.text(.65,.39,"",fontsize=10)
    fig.text(.035,.325,"Ansicht und Betriebsart",weight="bold")
    view=RadioButtons(fig.add_axes([.035,.22,.24,.095]),["Seitenansicht","Draufsicht","3D-Ansicht"])
    mode=RadioButtons(fig.add_axes([.035,.105,.24,.105]),["Gleichspannung","Wechselspannung vertikal","Lissajous-Figuren"])
    checks=CheckButtons(fig.add_axes([.77,.17,.21,.13]),["Elektrische Felder","Nachleuchten","Vollständige Figur"],[True,True,False])
    deflections=CheckButtons(fig.add_axes([.77,.065,.21,.095]),[r"$U_x$ aktiv",r"$U_y$ aktiv"],[True,True])
    fig.text(.30,.325,"Spannungen und Frequenzen",weight="bold")
    specs=[
        (r"Beschleunigung $U_\mathrm{B}$ / V",200,3000,1000,50),
        (r"Ablenkung $U_x$ / V",-400,400,100,5),
        (r"Ablenkung $U_y$ / V",-400,400,100,5),
        (r"Frequenz $f_x$ / Hz",.5,5,1,.5),
        (r"Frequenz $f_y$ / Hz",.5,5,2,.5),
        (r"Phasenverschiebung $\varphi$ / °",0,360,90,5)]
    sliders=[]
    for j,(label,lo,hi,val,step) in enumerate(specs):
        yy=.285-j*.038
        fig.text(.30,yy+.01,label,fontsize=9.5,va="center")
        sliders.append(GermanSlider(fig.add_axes([.51,yy,.20,.02]),"",lo,hi,valinit=val,valstep=step))
    play=Button(fig.add_axes([.30,.035,.13,.04]),"Pause")
    reset=Button(fig.add_axes([.45,.035,.14,.04]),"Zurücksetzen")
    clear=Button(fig.add_axes([.60,.035,.14,.04]),"Spur löschen")
    fig.text(.035,.009,"Idealisiertes Modell: homogene Felder, keine Randfelder oder Raumladung. Spannungen während eines Elektronendurchflugs als konstant angenommen.",fontsize=9)
    state=dict(t=0.,running=True,busy=False,trace=[])
    def params():
        return [s.val for s in sliders]
    def voltage(t):
        ua,ux,uy,fx,fy,ph=params()
        enabled_x,enabled_y=deflections.get_status()
        ux=ux if enabled_x else 0.
        uy=uy if enabled_y else 0.
        return ua,*voltages(t,["Gleichspannung","Wechselspannung vertikal","Lissajous-Figuren"].index(mode.value_selected),ux,uy,fx,fy,ph)
    def calc(t):
        ua,ux,uy=voltage(t)
        return ua,float(ux),float(uy)
    def draw(_=None):
        if state["busy"]:return
        ua,ux,uy=calc(state["t"])
        z,x,y,visible=beam(ua,ux,uy)
        field,trail,full=checks.get_status()
        v= view.value_selected
        side.set_visible(v!="3D-Ansicht");spatial.set_visible(v=="3D-Ansicht")
        if v!="3D-Ansicht":
            side.clear()
            coord=x if v=="Draufsicht" else y
            side.set(xlim=(-2,30),ylim=(-8,8),xlabel=r"$z$ / cm",ylabel=(r"$x$ / cm" if v=="Draufsicht" else r"$y$ / cm"))
            side.set_aspect("equal",adjustable="box")
            side.grid(alpha=.15)
            side.axhline(0,color="#9ba8b5",ls="--",lw=.8)
            side.plot([0,SCREEN*100],[6.5,6.5],color="#aebbc9")
            side.plot([0,SCREEN*100],[-6.5,-6.5],color="#aebbc9")
            side.add_patch(Rectangle((-.3,-.6),.5,1.2,color="#c66b35"))
            side.text(0,-2.5,"Glühkathode",fontsize=9,ha="left")
            for yy in [-1.4,.4]:
                side.add_patch(Rectangle((D_ACC*100-.13,yy),.26,1.,color="#8995a3"))
            side.text(D_ACC*100,2.1,"Anode",ha="center",fontsize=9)
            if field:
                side.annotate(r"$U_\mathrm{B}$",xy=(.3,1.3),xytext=(4.2,1.3),arrowprops=dict(arrowstyle="<->"),ha="center",fontsize=9)
            start,length,gap,u=(X1,LX,DX,ux) if v=="Draufsicht" else (Y1,LY,DY,uy)
            for sign in [-1,1]:
                side.add_patch(Rectangle((start*100,sign*gap*50-.1),length*100,.2,color="#8995a3"))
                side.text((start+length/2)*100,sign*(gap*50+.45),"+" if sign*u>0 else "−" if u else "0",ha="center",fontsize=10)
            side.text((start+length/2)*100,3.8,r"$U_x$" if v=="Draufsicht" else r"$U_y$",ha="center")
            if field and u:
                for zz in np.linspace(start*100+.3,(start+length)*100-.3,4):
                    side.annotate("",xy=(zz,-np.sign(u)*gap*40),xytext=(zz,np.sign(u)*gap*40),arrowprops=dict(arrowstyle="->",color="#487cb3",lw=1))
            side.plot([0,D_ACC*100],[0,0],color="#258d5a",lw=1.7)
            side.plot(z*100,coord*100,color="#258d5a",lw=2.2)
            side.plot([SCREEN*100]*2,[-R*100,R*100],color="#607c78",lw=4)
            side.scatter(z[-1]*100,coord[-1]*100,color="#258d5a",s=30,zorder=6)
            side.set_title("Draufsicht" if v=="Draufsicht" else "Seitenansicht")
            for a in (side.xaxis,side.yaxis):a.set_major_formatter(FuncFormatter(lambda value,pos:de(value,1)))
        else:
            elev,azim=spatial.elev,spatial.azim
            spatial.clear();spatial.view_init(elev=elev,azim=azim)
            spatial.plot(np.r_[0,z]*100,np.r_[0,x]*100,np.r_[0,y]*100,color="#258d5a",lw=2)
            for start,length,gap,axis in [(X1,LX,DX,0),(Y1,LY,DY,1)]:
                for sign in [-1,1]:
                    Z,W=np.meshgrid(np.linspace(start,start+length,2),np.linspace(-.018,.018,2))
                    A=np.zeros_like(Z)+sign*gap/2
                    spatial.plot_surface(Z*100,(A if axis==0 else W)*100,(W if axis==0 else A)*100,color="#8d9ba9",alpha=.65)
            angle=np.linspace(0,2*np.pi,100)
            spatial.plot(np.zeros_like(angle)+SCREEN*100,R*100*np.cos(angle),R*100*np.sin(angle),color="#607c78",lw=2)
            spatial.set(xlim=(0,30),ylim=(-8,8),zlim=(-8,8),xlabel=r"$z$ / cm",ylabel=r"$x$ / cm",zlabel=r"$y$ / cm")
            spatial.set_box_aspect((30,16,16))
            for a in (spatial.xaxis,spatial.yaxis,spatial.zaxis):a.set_major_formatter(FuncFormatter(lambda value,pos:de(value,1)))
        front.clear();front.set_facecolor("#142d25")
        front.add_patch(Circle((0,0),R*100,facecolor="#183b2c",edgecolor="#849e8e",lw=1.5))
        front.set(xlim=(-7,7),ylim=(-7,7),aspect="equal",xlabel=r"$x$ / cm",ylabel=r"$y$ / cm",title="Leuchtschirm")
        front.grid(color="#728b7d",alpha=.25)
        for a in (front.xaxis,front.yaxis):a.set_major_formatter(FuncFormatter(lambda value,pos:de(value,1)))
        if visible:state["trace"].append((state["t"],x[-1]*100,y[-1]*100))
        state["trace"]=[p for p in state["trace"] if state["t"]-p[0]<=TIME_WINDOW][-1000:]
        if trail and state["trace"]:
            arr=np.array(state["trace"]);alpha=np.clip(1-(state["t"]-arr[:,0])/TIME_WINDOW,.05,1)
            colors=np.column_stack([np.full(len(arr),.5),np.ones(len(arr)),np.full(len(arr),.45),alpha])
            front.scatter(arr[:,1],arr[:,2],s=7,c=colors)
        if full:
            ts=np.linspace(0,2,401);points=[]
            for tt in ts:
                b,xx,yy=calc(tt);_,xs,ys,ok=beam(b,xx,yy)
                if ok:points.append((xs[-1]*100,ys[-1]*100))
                else:points.append((np.nan,np.nan))
            a=np.asarray(points)
            front.plot(a[:,0],a[:,1],color="#6cba7a",lw=.8,alpha=.6)
        if visible:front.scatter(x[-1]*100,y[-1]*100,s=75,color="#d5ffb2",zorder=8)
        status.set_text(r"$U_\mathrm{B}$ = "+de(ua,0)+" V   |   "+r"$U_x$ = "+de(ux,1)+" V   |   "+r"$U_y$ = "+de(uy,1)+" V")
        info.set_text(r"$v_z=\sqrt{2eU_\mathrm{B}/m_\mathrm{e}}$ = "+de(speed(ua)/1e6,3)+" · 10⁶ m/s\n"+r"$E_\mathrm{kin}$ nach Beschleunigung = "+de(ua,0)+" eV")
        detail.set_text((r"$x$ = "+de(x[-1]*100,2)+" cm; "+r"$y$ = "+de(y[-1]*100,2)+" cm") if visible else "Kein Auftreffpunkt: Strahl trifft Platte oder verfehlt Schirm.")
        fig.canvas.draw_idle()
    def change(_=None):
        if state["busy"]:return
        state["trace"]=[];draw()
    def toggle(_):
        state["running"]=not state["running"]
        play.label.set_text("Pause" if state["running"] else "Fortsetzen")
    def tick():
        if state["running"]:
            state["t"]+=.04;draw()
    def restore(_):
        state["busy"]=True
        for s in sliders:s.reset()
        view.set_active(0);mode.set_active(0)
        for j,(a,b) in enumerate(zip(checks.get_status(),[True,True,False])):
            if a!=b:checks.set_active(j)
        for j,enabled in enumerate(deflections.get_status()):
            if not enabled:deflections.set_active(j)
        state.update(t=0.,trace=[],running=True,busy=False)
        play.label.set_text("Pause");draw()
    for s in sliders:s.on_changed(change)
    view.on_clicked(draw);mode.on_clicked(change);checks.on_clicked(draw);deflections.on_clicked(change)
    play.on_clicked(toggle);reset.on_clicked(restore)
    def erase(_):
        state["trace"]=[];draw()
    clear.on_clicked(erase)
    timer=fig.canvas.new_timer(interval=40);timer.add_callback(tick);timer.start()
    draw();plt.show()

if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
