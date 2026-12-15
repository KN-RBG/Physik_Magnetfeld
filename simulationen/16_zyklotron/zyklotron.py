"""Klassisches Zyklotron: analytische Kreisbewegung in den Duanten,
instantane Energieänderung am schmalen Beschleunigungsspalt.
Python 3, numpy, matplotlib. --test: Modelltests.
Keine relativistischen Effekte, Randfelder oder Raumladung.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from matplotlib.patches import Wedge
from matplotlib.ticker import FuncFormatter, MaxNLocator
E=1.602176634e-19
PARTICLES={"Proton":(E,1.67262192369e-27),"Deuteron":(E,3.3435837768e-27),"Alpha-Teilchen":(2*E,6.6446573357e-27)}
R=.30
BLUE="#2475bd"
GREEN="#268953"
RED="#cc4040"
PURPLE="#8853ad"

def de(x,n=3):
    return f"{x:.{n}f}".rstrip("0").rstrip(".").replace(".",",") if n else f"{x:.0f}"

def sci(x,n=3):
    if x==0:return "0"
    e=int(np.floor(np.log10(abs(x))))
    a=round(x/10**e,n)
    if abs(a)>=10:a/=10;e+=1
    return de(a,n)+" · 10"+str(e).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))

def resonance(q,m,B):
    return abs(q)*B/(2*np.pi*m)

def simulate(q,m,B,U,f,phase=0,max_crossings=2000):
    """Positive ions enter first dee along +x, B into the page.
    Injection at origin with 1 keV kinetic energy.
    At each return to x=0, apply signed work q U cos(2 pi f t + phase),
    with the alternating direction of the gap crossing included.
    Terminate on outer rim or if the thin-gap kick cannot be traversed.
    """
    w=abs(q)*B/m
    half=np.pi/w
    K=1000*E
    y0=0.;t0=0.;direction=1
    times=[];positions=[];energies=[];speeds=[];radii=[]
    kicks=[];exit_index=None;status="Maximale Anzahl an Halbumläufen erreicht"
    for j in range(max_crossings):
        gain=q*U*np.cos(2*np.pi*f*t0+phase)*direction
        if K+gain<=0:
            kicks.append((t0,K,gain,False))
            status="Am Spalt gestoppt – Energie reicht nicht aus"
            break
        K+=gain
        kicks.append((t0,K,gain,True))
        v=np.sqrt(2*K/m);r=v/w
        # Exact trajectory until first crossing of the circular outer rim.
        # x = s r sin(phi), y = y0+s r (1-cos(phi)).
        # distance squared = y0²+2r(r+s*y0)(1-cos(phi)).
        s=direction
        factor=2*r*(r+s*y0)
        end=np.pi
        escaped=False
        if y0*y0>=R*R:
            end=0.;escaped=True
        elif factor>0 and y0*y0+2*factor>=R*R:
            end=np.arccos(np.clip(1-(R*R-y0*y0)/factor,-1,1))
            escaped=True
        phi=np.linspace(0,end,81)
        x=s*r*np.sin(phi)
        y=y0+s*r*(1-np.cos(phi))
        t=t0+phi/w
        times.extend(t);positions.extend(zip(x,y))
        energies.extend(np.full(len(t),K));speeds.extend(np.full(len(t),v));radii.extend(np.full(len(t),r))
        if escaped:
            exit_index=len(times)-1
            status="Außenrand erreicht – idealisierte Auskopplung"
            # Field-free drift outside the idealised magnet, along the exit tangent.
            tangent=np.array([s*np.cos(end),s*np.sin(end)])
            drift=np.linspace(0,.12,41)[1:]
            exit_pos=np.array(positions[-1])
            positions.extend(exit_pos+drift[:,None]*tangent)
            times.extend(t[-1]+drift/v)
            energies.extend(np.full(len(drift),K))
            speeds.extend(np.full(len(drift),v))
            radii.extend(np.full(len(drift),np.nan))
            break
        y0+=2*s*r;t0+=half;direction=-s
    if not times:
        times=[0.];positions=[(0.,0.)];energies=[1000*E]
        speeds=[np.sqrt(2*1000*E/m)];radii=[speeds[0]/w]
    return dict(t=np.asarray(times),p=np.asarray(positions),K=np.asarray(energies),
                v=np.asarray(speeds),r=np.asarray(radii),kicks=kicks,status=status,exit_index=exit_index)

def tests():
    q,m=PARTICLES["Proton"];B=1.;U=2000.;f=resonance(q,m,B)
    d=simulate(q,m,B,U,f,max_crossings=6)
    assert np.isclose(f,q*B/(2*np.pi*m))
    assert len(d["kicks"])==6
    assert np.allclose([k[2]/E for k in d["kicks"]],U)
    assert np.allclose([k[1]/E for k in d["kicks"]],1000+U*np.arange(1,7))
    assert np.allclose(np.diff([k[0] for k in d["kicks"]]),.5/f)
    assert np.allclose(d["r"],m*d["v"]/(q*B))
    assert np.allclose(d["K"],m*d["v"]**2/2)
    a=simulate(q,m,B,0,f,max_crossings=4)
    assert np.allclose(a["K"]/E,1000)
    b=simulate(q,m,B,U,0,max_crossings=4)
    assert np.allclose([k[2]/E for k in b["kicks"]],[U,-U,U,-U])
    c=simulate(q,m,B,U,f,phase=np.pi)
    assert not c["kicks"][0][3]
    assert len(c["p"])==1
    d=simulate(q,m,.4,10000,resonance(q,m,.4))
    assert d["status"].startswith("Außenrand")
    i=d["exit_index"]
    assert i is not None
    assert np.isclose(np.linalg.norm(d["p"][i]),R)
    assert np.max(np.linalg.norm(d["p"][:i+1],axis=1))<=R+1e-10
    assert np.isclose(np.linalg.norm(d["p"][-1]-d["p"][i]),.12)
    assert np.allclose(d["K"][i:],d["K"][i])
    assert np.allclose(np.diff(d["p"][i:],axis=0),np.diff(d["p"][i:],axis=0)[0])
    default=simulate(q,m,1.,5000.,resonance(q,m,1.))
    assert default["exit_index"] is not None
    print("19 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,value):return de(value,2)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Zyklotron – Teilchenbeschleunigung und Resonanz",fontsize=17,y=.98)
    ax=fig.add_axes([.045,.39,.285,.48])
    zoom=fig.add_axes([.355,.48,.17,.32])
    g=fig.add_axes([.64,.65,.32,.20])
    rf=fig.add_axes([.64,.38,.32,.17])
    status=fig.text(.04,.925,"",fontsize=11,weight="bold")
    info=fig.text(.64,.925,"",fontsize=10,va="top")
    fig.text(.04,.30,"Teilchenart",weight="bold")
    particle=RadioButtons(fig.add_axes([.04,.15,.17,.13]),list(PARTICLES))
    fig.text(.25,.30,"Parameter",weight="bold")
    specs=[(r"$B$ / T",.2,1.5,1.,.05),
           (r"$U_0$ / kV",0,20,5,.5),
           (r"$f$ / MHz",0,25,resonance(*PARTICLES["Proton"],1.)/1e6,.05),
           (r"$\varphi_0$ / °",-180,180,0,5)]
    sliders=[]
    for i,(label,lo,hi,val,step) in enumerate(specs):
        yy=.267-i*.043
        fig.text(.25,yy+.01,label,fontsize=10,va="center")
        sliders.append(GermanSlider(fig.add_axes([.38,yy,.29,.022]),"",lo,hi,valinit=val,valstep=step))
    match=Button(fig.add_axes([.38,.085,.29,.035]),"Resonanzfrequenz einstellen")
    fig.text(.75,.30,"Darstellung / Diagramm",weight="bold")
    checks=CheckButtons(fig.add_axes([.75,.18,.22,.11]),["Magnetfeldsymbole","Gesamte Bahn","Spannungspfeil","Innen-Zoom"],[True,True,True,True])
    mode=RadioButtons(fig.add_axes([.75,.065,.22,.10]),["Kinetische Energie","Geschwindigkeit","Bahnradius"])
    play=Button(fig.add_axes([.04,.035,.15,.035]),"Pause")
    restart=Button(fig.add_axes([.22,.035,.15,.035]),"Neu starten")
    reset=Button(fig.add_axes([.40,.035,.15,.035]),"Zurücksetzen")
    notice=fig.text(.04,.008,"",fontsize=9)
    state=dict(fraction=0.,running=True,busy=False,cache=None,exact=specs[2][3]*1e6)
    def params():
        q,m=PARTICLES[particle.value_selected];b,u,f,p=[s.val for s in sliders]
        return q,m,b,u*1000,state["exact"] if state["exact"] is not None else f*1e6,np.deg2rad(p)
    def draw(_=None):
        if state["busy"]:return
        q,m,B,U,f,phase=params()
        if state["cache"] is None:state["cache"]=simulate(q,m,B,U,f,phase)
        d=state["cache"];k=int(state["fraction"]*(len(d["t"])-1));t=d["t"][k]
        symbols,full,voltage_arrow,show_zoom=checks.get_status()
        ax.clear();ax.set(xlim=(-43,43),ylim=(-43,43),aspect="equal",xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        ax.set_title("Duanten und Beschleunigungsspalt",fontsize=11)
        # Thin gap visualised with a small white strip; flight across it is instantaneous in the model.
        for theta1,theta2,col in [(-90,90,"#e3edf6"),(90,270,"#ece6f3")]:
            ax.add_patch(Wedge((0,0),30,theta1,theta2,facecolor=col,edgecolor="#718096",lw=1.3))
        ax.axvspan(-.35,.35,color="white",zorder=2)
        ax.text(17,26,"Duant 1",ha="center",fontsize=10)
        ax.text(-17,26,"Duant 2",ha="center",fontsize=10)
        if symbols:
            for x in range(-24,25,8):
                for y in range(-24,25,8):
                    if x*x+y*y<26**2 and x:ax.text(x,y,"⊗",color=BLUE,alpha=.45,ha="center",va="center",fontsize=10)
        p=d["p"]*100
        i=d["exit_index"]
        end=i if i is not None else len(p)-1
        past=min(k,end)
        first=max(0,past-324)
        if full:
            ax.plot(*p[:end+1].T,color="#a4bdac",alpha=.32,lw=.45,zorder=3)
        ax.plot(*p[first:past+1].T,color=GREEN,lw=.85,zorder=4)
        if i is not None:
            ax.plot(*p[i:].T,color=PURPLE,lw=1,ls="--",alpha=.65,zorder=4)
            ax.scatter(*p[i],facecolors="white",edgecolors=PURPLE,s=35,zorder=6)
            ax.annotate("Auskopplung",xy=p[i],xytext=p[-1]*.83,
                        fontsize=8,color=PURPLE,ha="center",
                        arrowprops=dict(arrowstyle="-",color=PURPLE,lw=.6))
            if k>=i:ax.plot(*p[i:k+1].T,color=GREEN,lw=1.6,zorder=5)
        zoom.clear()
        zoom.set_visible(show_zoom)
        if show_zoom:
            extent=max(2.,float(np.max(np.abs(p[first:past+1])))*1.15)
            zoom.set(xlim=(-extent,extent),ylim=(-extent,extent),aspect="equal",
                     xlabel=r"$x$ / cm",ylabel=r"$y$ / cm",title="Bahn-Detail (Auto-Zoom)")
            zoom.axvline(0,color="#718096",lw=.7,ls="--")
            if full:zoom.plot(*p[:past+1].T,color="#a4bdac",lw=.45,alpha=.3)
            zoom.plot(*p[first:past+1].T,color=GREEN,lw=.85)
            if k<=end:zoom.scatter(*p[k],color=GREEN,s=23)
            zoom.grid(alpha=.15)
        ax.scatter(*p[k],color=GREEN,s=32,zorder=6)
        ax.scatter(0,0,color="#536478",s=13,zorder=5)
        V=U*np.cos(2*np.pi*f*t+phase)
        if voltage_arrow and abs(V)>1e-9:
            ax.annotate("",xy=(np.sign(V)*4,-32),xytext=(-np.sign(V)*4,-32),
                        arrowprops=dict(arrowstyle="->",color=PURPLE,lw=2))
        ax.text(0,-29.7,"Spalt",ha="center",va="bottom",fontsize=8)
        ax.grid(alpha=.14)
        g.clear()
        if mode.value_selected=="Kinetische Energie":
            val=d["K"]/E/1000;ylabel=r"$E_\mathrm{kin}$ / keV"
        elif mode.value_selected=="Geschwindigkeit":
            val=d["v"];ylabel=r"$v$ / (m/s)"
        else:val=d["r"]*100;ylabel=r"$r$ / cm"
        g.plot(d["t"]*1e6,val,color=GREEN,lw=1.7)
        g.scatter(t*1e6,val[k],color=GREEN,s=24,zorder=5)
        g.set(xlabel=r"$t$ / µs",ylabel=ylabel)
        g.grid(alpha=.2)
        if mode.value_selected=="Geschwindigkeit":g.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:sci(x,1)))
        g.tick_params(axis="both",labelsize=9)
        zoom.tick_params(axis="both",labelsize=9)
        rf.tick_params(axis="both",labelsize=9)
        rf.clear()
        # Show the RF around the current time, with actual crossing instants.
        T=1/resonance(q,m,B)
        lo=max(0.,t-2*T);hi=max(lo+4*T,t+T)
        tt=np.linspace(lo,hi,801)
        rf.plot(tt*1e6,U*np.cos(2*np.pi*f*tt+phase)/1000,color=PURPLE)
        for tk,K,gain,ok in d["kicks"]:
            if lo<=tk<=hi:
                rf.scatter(tk*1e6,U*np.cos(2*np.pi*f*tk+phase)/1000,color=GREEN if ok and gain>=0 else RED,s=22,zorder=5)
        rf.axvline(t*1e6,color="#536478",ls="--",lw=1)
        rf.set(xlabel=r"$t$ / µs",ylabel=r"$U$ / kV",title="Spaltspannung und Durchgänge")
        rf.grid(alpha=.2)
        for A in [ax,zoom,g,rf]:
            for axis in (A.xaxis,A.yaxis):
                axis.set_major_locator(MaxNLocator(5))
                if not (A is g and axis is g.yaxis and mode.value_selected=="Geschwindigkeit"):
                    axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,2)))
        f0=resonance(q,m,B)
        status.set_text((d["status"] if state["fraction"]>=1 else "Teilchen ausgekoppelt" if i is not None and k>=i else "Teilchen im Zyklotron")+"   |   "+r"$f_\mathrm{res}$ = "+de(f0/1e6,3)+" MHz")
        info.set_text(r"$v$ = "+sci(d["v"][k])+" m/s   |   "+r"$E_\mathrm{kin}$ = "+sci(d["K"][k])+" J\n"+(r"$r$ = "+de(d["r"][k]*100,2)+" cm" if np.isfinite(d["r"][k]) else "Feldfreier Austritt")+"   |   "+r"$f/f_\mathrm{res}$ = "+de(f/f0,4))
        notice.set_text("Klassisches Modell: 1 keV Injektionsenergie; maximal 2 000 Halbumläufe. Auskopplung idealisiert: feldfreie Tangente ab Magnetrand.")
        fig.canvas.draw_idle()
    def change(_=None):
        if state["busy"]:return
        state.update(cache=None,fraction=0.);draw()
    def frequency_change(_=None):
        if state["busy"]:return
        state["exact"]=None;change()
    def select(_):
        q,m,B,U,f,phase=params()
        target=resonance(q,m,B)
        if not 0<=target<=25e6:return
        state["busy"]=True;sliders[2].set_val(target/1e6);state["busy"]=False
        state["exact"]=target;change()
    def tick():
        if state["running"]:
            state["fraction"]=min(1.,state["fraction"]+.006)
            if state["fraction"]>=1:state["running"]=False;play.label.set_text("Start")
            draw()
    def start(_):
        state.update(fraction=0.,running=True);play.label.set_text("Pause");draw()
    def toggle(_):
        if state["fraction"]>=1:state["fraction"]=0.
        state["running"]=not state["running"];play.label.set_text("Pause" if state["running"] else "Start")
    def restore(_):
        state["busy"]=True
        for s in sliders:s.reset()
        particle.set_active(0);mode.set_active(0)
        for i,(a,b) in enumerate(zip(checks.get_status(),[True,True,True,True])):
            if a!=b:checks.set_active(i)
        state.update(busy=False,cache=None,exact=specs[2][3]*1e6);start(None)
    for i,s in enumerate(sliders):s.on_changed(frequency_change if i==2 else change)
    particle.on_clicked(change);checks.on_clicked(draw);mode.on_clicked(draw)
    match.on_clicked(select);play.on_clicked(toggle);restart.on_clicked(start);reset.on_clicked(restore)
    timer=fig.canvas.new_timer(interval=70);timer.add_callback(tick);timer.start()
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
