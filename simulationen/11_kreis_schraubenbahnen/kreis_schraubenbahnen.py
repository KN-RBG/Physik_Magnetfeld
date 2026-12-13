"""Kreis- und Schraubenbahnen im homogenen Magnetfeld.
Kursstufe. Benötigt numpy, matplotlib. --test führt Modelltests aus.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from matplotlib.ticker import FuncFormatter

E=1.602176634e-19
ME=9.1093837139e-31
MP=1.67262192369e-27
PARTICLES={"Elektron":(-E,ME),"Proton":(E,MP),"Alpha-Teilchen":(2*E,6.6446573357e-27)}
BLUE="#2475bd"
RED="#cc4040"
GREEN="#268953"
PURPLE="#8853ad"

def de(value, digits=2):
    if abs(value)<.5*10**(-digits):value=0.
    return f"{value:.{digits}f}".rstrip("0").rstrip(".").replace(".",",") if digits else f"{value:.0f}"

def model(t,q,m,B,v,alpha):
    """Start am Ursprung, Anfangsgeschwindigkeit in x-z-Ebene, B entlang z."""
    a=np.deg2rad(alpha)
    vp=v*np.sin(a)
    vz=v*np.cos(a)
    if abs(vp)<1e-12*v:vp=0.
    if abs(vz)<1e-12*v:vz=0.
    t=np.asarray(t,dtype=float)
    w=q*B/m
    p=w*t
    # np.sinc avoids cancellation and division by zero for B=0.
    x=vp*t*np.sinc(p/np.pi)
    y=-vp*t*np.sin(p/2)*np.sinc(p/(2*np.pi))
    z=vz*t
    pos=np.stack([x,y,z],axis=-1)
    vel=np.stack([vp*np.cos(p),-vp*np.sin(p),np.zeros_like(t)+vz],axis=-1)
    force=q*np.cross(vel,np.array([0.,0.,B]))
    return pos,vel,force

def quantities(q,m,B,v,alpha):
    vp=v*np.sin(np.deg2rad(alpha))
    vz=v*np.cos(np.deg2rad(alpha))
    if abs(vp)<1e-12*v:vp=0.
    if abs(vz)<1e-12*v:vz=0.
    w=abs(q*B/m)
    if w==0:return vp,vz,None,None,None
    T=2*np.pi/w
    return vp,vz,abs(vp)/w,T,vz*T

def tests():
    q,m=PARTICLES["Elektron"]; B=.01; v=1e6
    vp,vz,r,T,h=quantities(q,m,B,v,90)
    p,u,f=model(np.linspace(0,T,101),q,m,B,v,90)
    assert np.allclose(p[-1],0,atol=1e-10)
    assert np.allclose(np.hypot(p[:,0],p[:,1]-r),r)
    assert np.allclose(np.linalg.norm(u,axis=1),v)
    assert np.allclose(np.sum(u*f,axis=1),0,atol=1e-20)
    assert f[0,1]>0
    assert model(0,-q,m,B,v,90)[2][1]<0
    assert model(0,q,m,-B,v,90)[2][1]<0
    assert np.allclose(model(T,q,m,B,v,0)[0],[0,0,v*T])
    assert np.allclose(model(T,q,m,B,v,180)[0],[0,0,-v*T])
    assert np.allclose(model(T,q,m,0,v,90)[0],[v*T,0,0])
    _,_,r2,T2,h2=quantities(q,m,2*B,v,45)
    assert np.isclose(T2,T/2,atol=0)
    assert np.isclose(r2,r/np.sqrt(2)/2,atol=0)
    assert np.isclose(model(T2,q,m,2*B,v,45)[0][2],h2)
    assert quantities(q,m,0,v,45)[2] is None
    print("14 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,value):return de(value,2)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Kreis- und Schraubenbahnen geladener Teilchen",fontsize=17,y=.975)
    ax=fig.add_axes([.035,.365,.49,.50],projection="3d")
    top=fig.add_axes([.55,.57,.19,.28])
    side=fig.add_axes([.79,.57,.18,.28])
    read=fig.text(.04,.915,"",fontsize=12,weight="bold")
    fig.text(.55,.48,"Messwerte",fontsize=11,weight="bold")
    info=fig.text(.55,.455,"",fontsize=10,va="top",linespacing=1.6)
    fig.text(.04,.265,"Teilchenart",weight="bold")
    particle=RadioButtons(fig.add_axes([.04,.115,.18,.13]),list(PARTICLES))
    fig.text(.26,.265,"Parameter",weight="bold")
    specs=[
        (r"Flussdichte $B_z$ / mT",-30,30,10,1),
        (r"Geschwindigkeit $v$ / (km/s)",100,3000,1000,50),
        (r"Eintrittswinkel $\alpha$ / °",0,180,60,1),
        (r"Anzahl Umläufe",1,5,3,1)]
    sliders=[]
    for i,(label,lo,hi,val,step) in enumerate(specs):
        yy=[.225,.182,.139,.081][i]
        fig.text(.26,yy+.01,label,fontsize=10,va="center")
        sliders.append(GermanSlider(fig.add_axes([.45,yy,.22,.022]),"",lo,hi,valinit=val,valstep=step))
    # Special angles: visible markers and direct selection, retaining 1° steps.
    angle_slider=sliders[2]
    angle_ax=angle_slider.ax
    for degree in (0,90,180):
        angle_ax.plot([degree,degree],[.0,.22],
                      transform=angle_ax.get_xaxis_transform(),
                      color="#25384a",lw=1.6,zorder=6,clip_on=False)
    angle_buttons=[]
    for degree,x in zip((0,90,180),(.45,.525,.60)):
        btn=Button(fig.add_axes([x,.107,.069,.023]),f"{degree}°",
                   color="#eaf0f6",hovercolor="#c8dcec")
        btn.label.set_fontsize(9)
        btn.on_clicked(lambda event,d=degree:angle_slider.set_val(d))
        angle_buttons.append(btn)
    fig.text(.77,.265,"Darstellung",weight="bold")
    checks=CheckButtons(fig.add_axes([.77,.10,.20,.145]),[r"Magnetfeld $B$",r"Geschwindigkeit $v$",r"Lorentzkraft $F_\mathrm{L}$","Komponenten","Gesamte Bahn"],[True,True,True,False,True])
    play=Button(fig.add_axes([.04,.035,.15,.042]),"Pause")
    reset=Button(fig.add_axes([.23,.035,.15,.042]),"Zurücksetzen")
    restart=Button(fig.add_axes([.42,.035,.15,.042]),"Neu starten")
    camera=Button(fig.add_axes([.61,.035,.20,.042]),"Ansicht zurücksetzen")
    fig.text(.04,.008,"Homogenes Magnetfeld, klassische Mechanik. Vektorpfeile schematisch; Animation in Zeitlupe.",fontsize=9)
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    fig.legend(handles=[Line2D([0],[0],color=GREEN,label="Teilchenbahn"),
                        Line2D([0],[0],color=BLUE,label=r"$B$"),
                        Line2D([0],[0],color=PURPLE,label=r"$v$"),
                        Line2D([0],[0],color=RED,label=r"$F_\mathrm{L}$")],
               loc="center",bbox_to_anchor=(.27,.335),ncol=4,frameon=False,fontsize=10)
    state={"fraction":0.,"running":True,"busy":False,"key":None}
    def params():
        q,m=PARTICLES[particle.value_selected]
        b,v,a,n=[s.val for s in sliders]
        return q,m,b*.001,v*1000,a,n
    def current():
        q,m,B,v,a,n=params()
        vp,vz,r,T,h=quantities(q,m,B,v,a)
        # With no field, use a reference flight distance (not a fictitious period).
        duration=n*T if T is not None else .2/v
        return q,m,B,v,a,n,vp,vz,r,T,h,duration
    def setup():
        q,m,B,v,a,n,vp,vz,r,T,h,duration=current()
        ts=np.linspace(0,duration,1001)
        p,_,_=model(ts,q,m,B,v,a)
        # Same geometric scale in all spatial directions, using a local length unit.
        span=max(float(np.ptp(p,axis=0).max()),1e-12)
        scale=1e3 if span<.3 else 1. if span>=3 else 100.
        unit={1e3:"mm",100.:"cm",1.:"m"}[scale]
        P=p*scale
        pad=max(span*scale*.12,1e-9)
        limits=[]
        for j in range(3):
            mid=(P[:,j].max()+P[:,j].min())/2
            half=max(np.ptp(P[:,j])/2+pad,span*scale*.12)
            limits.append((mid-half,mid+half))
        state.update(P=P,scale=scale,unit=unit,limits=limits,duration=duration)
    def draw(_=None):
        if state["busy"]:return
        q,m,B,v,a,n,vp,vz,r,T,h,duration=current()
        key=params()
        if state["key"]!=key:
            setup();state["key"]=key
        P=state["P"];scale=state["scale"];unit=state["unit"];lims=state["limits"]
        t=duration*state["fraction"]
        p,u,f=model(t,q,m,B,v,a)
        point=p*scale
        field,velocity,force,components,full=checks.get_status()
        elev,azim=ax.elev,ax.azim
        ax.clear();ax.view_init(elev=elev,azim=azim)
        # Equal physical scale with a minimum display width in each direction.
        # Avoid a narrow 3D box, which causes overlapping tick labels.
        extent3=max(b-a for a,b in lims)
        display_limits=[]
        for lo,hi in lims:
            mid=(lo+hi)/2
            half=max((hi-lo)/2,.32*extent3)
            display_limits.append((mid-half,mid+half))
        ax.set(xlim=display_limits[0],ylim=display_limits[1],zlim=display_limits[2])
        ax.set_box_aspect([b-a for a,b in display_limits])
        ax.set_proj_type("ortho")
        # Fixed axis key; numeric scales are available in the two projections.
        ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
        ax.set_xlabel("");ax.set_ylabel("");ax.set_zlabel("")
        ax.text2D(.02,.02,r"Achsen: $x$, $y$, $z$  / "+unit,transform=ax.transAxes,fontsize=9)
        for j,name in enumerate(["x","y","z"]):
            origin=np.array([v[0] for v in display_limits])
            end=origin.copy();end[j]=display_limits[j][1]
            ax.quiver(*origin,*(end-origin),color="#607080",linewidth=.9,arrow_length_ratio=.055)
            ax.text(*end,"$"+name+"$",color="#405060",fontsize=10)
        ax.set_title("3D-Teilchenbahn (mit Maus drehen)",fontsize=11,pad=12)
        extent=max(b-a for a,b in lims)
        size=extent*.14
        if full:ax.plot(*P.T,color="#a4bdac",lw=1.2)
        past=np.vstack((P[:max(1,int(state["fraction"]*1000)+1)],point))
        ax.plot(*past.T,color=GREEN,lw=2)
        ax.scatter(*point,color=GREEN,s=32)
        ax.scatter(0,0,0,color="#657382",s=13)
        def vector(origin,d,color,name):
            ax.quiver(*origin,*d,color=color,arrow_length_ratio=.22,linewidth=1.7)
            # Vector labels are shown in the fixed legend, not on the moving arrows.
        if field and B:
            for x0,y0 in [(lims[0][0]+.13*(lims[0][1]-lims[0][0]),lims[1][0]+.13*(lims[1][1]-lims[1][0])),(lims[0][1]-.13*(lims[0][1]-lims[0][0]),lims[1][1]-.13*(lims[1][1]-lims[1][0]))]:
                z0=sum(lims[2])/2
                vector(np.array([x0,y0,z0]),np.array([0,0,np.sign(B)*size]),BLUE,r"$B$")
        if velocity:vector(point,u/v*size,PURPLE,r"$v$")
        if force and np.linalg.norm(f)>0:vector(point,f/np.linalg.norm(f)*size,RED,r"$F_\mathrm{L}$")
        if components:
            if vp:vector(point,np.array([u[0],u[1],0])/v*size,"#986bb5",r"$v_\perp$")
            if vz:vector(point,np.array([0,0,u[2]])/v*size,"#526bb4",r"$v_\parallel$")
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,2)))
        for A,j,k,title in [(top,0,1,"Querschnitt"),(side,2,0,"Seitenprojektion")]:
            A.clear();A.set_title(title,fontsize=10)
            A.set(xlim=lims[j],ylim=lims[k],xlabel="$"+"xyz"[j]+"$ / "+unit,ylabel="$"+"xyz"[k]+"$ / "+unit)
            A.set_aspect("equal",adjustable="box");A.grid(alpha=.22)
            if full:A.plot(P[:,j],P[:,k],color="#a4bdac")
            A.plot(past[:,j],past[:,k],color=GREEN,lw=2);A.scatter(point[j],point[k],color=GREEN,s=22)
            if velocity:A.annotate("",xy=(point[j]+u[j]/v*size,point[k]+u[k]/v*size),xytext=(point[j],point[k]),arrowprops=dict(arrowstyle="->",color=PURPLE))
            if force and np.linalg.norm(f)>0:
                d=f/np.linalg.norm(f)*size
                A.annotate("",xy=(point[j]+d[j],point[k]+d[k]),xytext=(point[j],point[k]),arrowprops=dict(arrowstyle="->",color=RED))
            for axis in (A.xaxis,A.yaxis):axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,2)));axis.set_major_locator(MaxNLocator(4))
        kind="Geradlinige Bewegung" if B==0 or vp==0 else "Kreisbahn" if vz==0 else "Schraubenbahn"
        read.set_text(kind+"   |   "+particle.value_selected+"   |   "+r"$\alpha$ = "+de(a,0)+"°")
        if T is None:
            result="Magnetfeld aus: keine Umlaufdauer / kein Bahnradius"
        elif vp==0:
            result=r"Keine Kreisbahn; Zyklotronperiode $T$ = "+de(T*1e6,5)+" µs"
        else:
            result=r"$r$ = "+de(r*scale,3)+" "+unit+"     "+r"$T$ = "+de(T*1e6,5)+" µs     "+r"$h$ = "+de(h*scale,3)+" "+unit
        info.set_text(r"$v_\perp$ = "+de(vp/1000,1)+" km/s     "+r"$v_\parallel$ = "+de(vz/1000,1)+" km/s\n"+result+"\n"+r"$t$ = "+de(t*1e6,5)+" µs     "+r"$E_\mathrm{kin}$ = "+de(.5*m*v*v/E,2)+" eV"+"\n"+r"$|F_\mathrm{L}|$ = "+de(np.linalg.norm(f)*1e15,3)+" fN")
        fig.canvas.draw_idle()
    def change(_=None):
        if state["busy"]:return
        state["fraction"]=0.;draw()
    def tick():
        if state["running"]:
            state["fraction"]=min(1.,state["fraction"]+.006)
            if state["fraction"]>=1.:
                state["running"]=False;play.label.set_text("Start")
            draw()
    def toggle(_):
        if state["fraction"]>=1.:state["fraction"]=0.
        state["running"]=not state["running"]
        play.label.set_text("Pause" if state["running"] else "Start")
    def start(_):
        state.update(fraction=0.,running=True);play.label.set_text("Pause");draw()
    def restore(_):
        state["busy"]=True
        for s in sliders:s.reset()
        particle.set_active(0)
        for i,(a,b) in enumerate(zip(checks.get_status(),[True,True,True,False,True])):
            if a!=b:checks.set_active(i)
        ax.view_init(elev=25,azim=-60)
        state["busy"]=False;start(None)
    def view_reset(_):
        ax.view_init(elev=25,azim=-60);draw()
    for s in sliders:s.on_changed(change)
    particle.on_clicked(change);checks.on_clicked(draw)
    play.on_clicked(toggle);reset.on_clicked(restore);restart.on_clicked(start);camera.on_clicked(view_reset)
    ax.view_init(elev=25,azim=-60)
    timer=fig.canvas.new_timer(interval=50);timer.add_callback(tick);timer.start()
    draw();plt.show()

if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
