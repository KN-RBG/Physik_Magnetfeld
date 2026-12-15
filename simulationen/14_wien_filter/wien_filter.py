"""Wien'sches Filter – Kursstufe. numpy, matplotlib.
--test prüft das analytische Modell. Homogene gekreuzte Felder, klassische Mechanik.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
ELEM=1.602176634e-19
PARTICLES={"Elektron":(-ELEM,9.1093837139e-31),"Proton":(ELEM,1.67262192369e-27),"Alpha-Teilchen":(2*ELEM,6.6446573357e-27)}
L=.12
G=.06
SCREEN=.18
AP=.003
BLUE="#2475bd"
RED="#cc4040"
GREEN="#268953"
PURPLE="#8853ad"

def de(x,n=3):
    return f"{x:.{n}f}".rstrip("0").rstrip(".").replace(".",",") if n else f"{x:.0f}"

def sci(x,n=3):
    if x==0:return "0"
    exponent=int(np.floor(np.log10(abs(x))))
    mantissa=round(x/10**exponent,n)
    if abs(mantissa)>=10:
        mantissa/=10;exponent+=1
    return de(mantissa,n)+" · 10"+str(exponent).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))

class VelocitySlider(Slider):
    def _format(self,value):return sci(value,3)

def model(t,q,m,E,B,v):
    """E along +y, B along +z; initial velocity along +x."""
    t=np.asarray(t,dtype=float)
    w=q*B/m
    p=w*t
    # Stable expressions including B=0.
    a=q*(E-v*B)/m
    x=v*t+a*w*t**3/6*np.where(np.abs(p)<.001,1-p*p/20,
                              np.divide(6*(p-np.sin(p)),p**3,out=np.ones_like(p),where=np.abs(p)>=.001))
    y=a*.5*t*t*np.sinc(p/(2*np.pi))**2
    vx=v+a*w*.5*t*t*np.sinc(p/(2*np.pi))**2
    vy=a*t*np.sinc(p/np.pi)
    return np.stack((x,y),axis=-1),np.stack((vx,vy),axis=-1)

def beam(q,m,E,B,v):
    w=abs(q*B/m)
    duration=min(8*L/v,2*np.pi/w) if w and abs(E-v*B)>1e-10*max(abs(E),abs(v*B),1) else 2*L/v
    # A full cyclotron period is not sufficient with a slow guiding-centre drift.
    # Extend the observation window while resolving the gyroperiod.
    if w and E/B>0:duration=max(duration,min(8*L/v,2*L/(E/B)))
    n=int(np.clip(np.ceil(duration*w*40/(2*np.pi)),2000,60000))
    t=np.linspace(0,duration,n+1)
    p,u=model(t,q,m,E,B,v)
    bad=np.flatnonzero((p[:,0]>=L)|(p[:,0]<-1e-10)|(np.abs(p[:,1])>=G/2))
    outcome="Im Feld";screen=None
    if len(bad):
        i=bad[0];lo=t[max(0,i-1)];hi=t[i]
        for _ in range(40):
            mid=(lo+hi)/2
            pt,_=model(mid,q,m,E,B,v)
            if pt[0]>=L or pt[0]<-1e-10 or abs(pt[1])>=G/2:hi=mid
            else:lo=mid
        end,vel=model(hi,q,m,E,B,v)
        t=np.r_[t[:i],hi];p=np.vstack((p[:i],end));u=np.vstack((u[:i],vel))
        if end[0]>=L-1e-9 and abs(end[1])<G/2 and vel[0]>0:
            screen=end[1]+(SCREEN-L)*vel[1]/vel[0]
            outcome="Durchgelassen" if abs(screen)<=AP else "Blende verfehlt"
        else:outcome="Platte / Eingang"
    return dict(t=t,p=p,u=u,outcome=outcome,screen=screen)

def tests():
    q,m=PARTICLES["Elektron"];v=1e6;B=.001;E=v*B
    p,u=model(np.linspace(0,1e-7,50),q,m,E,B,v)
    assert np.allclose(p[:,1],0) and np.allclose(u[:,0],v)
    assert beam(q,m,E,B,v)["outcome"]=="Durchgelassen"
    assert beam(-q,m,E,B,v)["outcome"]=="Durchgelassen"
    p,u=model(1e-8,q,m,1000,0,v)
    assert np.isclose(p[1],q*1000/m*.5e-16,rtol=1e-10)
    assert np.isclose(p[0],.01)
    p,u=model(np.linspace(0,1e-7,50),q,m,0,B,v)
    assert np.allclose(np.linalg.norm(u,axis=1),v)
    assert model(1e-9,q,m,E,B,.8*v)[0][1]<0
    assert model(1e-9,q,m,E,B,1.2*v)[0][1]>0
    assert model(1e-9,-q,m,E,B,.8*v)[0][1]>0
    assert beam(q,m,0,0,v)["outcome"]=="Durchgelassen"
    print("10 Modelltests bestanden")

class GermanSlider(Slider):
    def _format(self,value):return de(value,2)

def main():
    fig=plt.figure(figsize=(16,9))
    fig.suptitle("Wien’sches Filter – Geschwindigkeitsselektion",fontsize=17,y=.98)
    ax=fig.add_axes([.065,.43,.58,.42])
    graph=fig.add_axes([.73,.49,.24,.31])
    status=fig.text(.04,.92,"",fontsize=12,weight="bold")
    info=fig.text(.73,.405,"",fontsize=10,va="top",linespacing=1.2)
    fig.text(.04,.31,"Teilchenart",weight="bold")
    particle=RadioButtons(fig.add_axes([.04,.15,.17,.13]),list(PARTICLES))
    fig.text(.25,.31,"Feldstärken und Geschwindigkeit",weight="bold")
    specs=[(r"Feldstärke $E_y$ / (kV/m)",-5,5,1,.05),
           (r"Flussdichte $B_z$ / mT",-5,5,1,.05),
           (r"Eintrittsgeschwindigkeit $v_0$ / (m/s)",100000,5000000,1000000,25000)]
    sliders=[]
    for i,(label,lo,hi,val,step) in enumerate(specs):
        yy=.265-i*.06
        fig.text(.23,yy+.01,label,fontsize=9,va="center")
        cls=VelocitySlider if i==2 else GermanSlider
        sliders.append(cls(fig.add_axes([.46,yy,.18,.023]),"",lo,hi,valinit=val,valstep=step))
    match=Button(fig.add_axes([.46,.095,.21,.035]),r"$v_0=E/B$ einstellen")
    fig.text(.74,.245,"Darstellung",weight="bold",va="bottom")
    checks=CheckButtons(fig.add_axes([.74,.065,.23,.17]),["Elektrisches Feld","Magnetfeld","Kraftvektoren","Teilchenstrahl","Gesamte Bahn"],[True,True,True,False,True])
    play=Button(fig.add_axes([.04,.045,.15,.04]),"Pause")
    restart=Button(fig.add_axes([.22,.045,.15,.04]),"Neu starten")
    reset=Button(fig.add_axes([.40,.045,.15,.04]),"Zurücksetzen")
    notice=fig.text(.04,.014,"Homogene Felder; Randfelder vernachlässigt. Kräftepfeile mit gemeinsamem Maßstab.",fontsize=9)
    state=dict(fraction=0.,running=True,busy=False,cache=None,exact=None)
    def params():
        q,m=PARTICLES[particle.value_selected];e,b,v=[s.val for s in sliders]
        return q,m,e*1000,b*.001,state["exact"] if state["exact"] is not None else v
    def draw(_=None):
        if state["busy"]:return
        q,m,e,b,v=params()
        if state["cache"] is None:
            central=beam(q,m,e,b,v)
            speeds=np.linspace(.6*v,1.4*v,9)
            others=[beam(q,m,e,b,s) for s in speeds]
            state["cache"]=central,speeds,others
        d,speeds,others=state["cache"]
        ef,bf,forces,multi,full=checks.get_status()
        k=int(state["fraction"]*(len(d["t"])-1));p=d["p"][k];u=d["u"][k]
        ax.clear();ax.set(xlim=(-2,20),ylim=(-5,5),aspect="equal",xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        ax.set_title("Gekreuzte Felder und Austrittsblende",fontsize=11)
        ax.add_patch(Rectangle((0,-3),12,6,facecolor="#edf4fa",edgecolor="none"))
        for y in [-3,3]:
            ax.plot([0,12],[y,y],color="#718096",lw=5)
            if e:ax.text(6,y+np.sign(y)*.4,"+" if y*e<0 else "−",ha="center",fontsize=13)
        if bf and b:
            for x in np.arange(1,12,2):
                for y in [-2,0,2]:ax.text(x,y,"⊙" if b>0 else "⊗",color=BLUE,ha="center",va="center",alpha=.7)
        if ef and e:
            for x in [2,6,10]:
                ax.annotate("",xy=(x,np.sign(e)*2.6),xytext=(x,-np.sign(e)*2.6),arrowprops=dict(arrowstyle="->",color=PURPLE,lw=1,alpha=.55))
        for lo,hi in [(-5,-AP*100),(AP*100,5)]:ax.plot([SCREEN*100]*2,[lo,hi],color="#536478",lw=5)
        ax.text(SCREEN*100,4.6,"Blende",ha="center",fontsize=10)
        ax.plot([-1,0],[0,0],color=GREEN,lw=2)
        def trajectory(item,col,alpha):
            P=item["p"]*100
            i=int(state["fraction"]*(len(P)-1))
            if full:ax.plot(*P.T,color=col,alpha=.22,lw=1)
            ax.plot(*P[:i+1].T,color=col,alpha=alpha,lw=1.5)
            if i==len(P)-1 and item["screen"] is not None:
                ax.plot([P[-1,0],SCREEN*100],[P[-1,1],item["screen"]*100],color=col,alpha=alpha,lw=1.3,clip_on=True)
        if multi:
            for s,item in zip(speeds,others):
                trajectory(item,BLUE if s<v else RED,.65)
        trajectory(d,GREEN,1);ax.scatter(*(p*100),color=GREEN,s=32,zorder=6)
        Fe=np.array([0,q*e]);Fb=q*b*np.array([u[1],-u[0]])
        if forces:
            norm=max(abs(q*e),abs(q*b)*v,np.linalg.norm(Fb),1e-30)
            for vec,col in [(Fe,PURPLE),(Fb,BLUE),(Fe+Fb,RED)]:
                if np.linalg.norm(vec)>0:ax.annotate("",xy=p*100+vec/norm*1.5,xytext=p*100,arrowprops=dict(arrowstyle="->",color=col,lw=2))
        graph.clear()
        graph.set_title("Kraftbeträge in Abhängigkeit von\nder Eintrittsgeschwindigkeit",fontsize=10)
        vv=np.linspace(0,max(v*1.5,1e6),100)
        graph.plot(vv,np.full_like(vv,abs(q*e)),color=PURPLE,label=r"$|F_\mathrm{el}|$")
        graph.plot(vv,abs(q*b)*vv,color=BLUE,label=r"$|F_\mathrm{L}|$")
        graph.axvline(v,color=GREEN,ls="--")
        graph.set(xlabel=r"$v_0$ / (m/s)",ylabel=r"$F$ / N",ylim=(0,max(abs(q*e),abs(q*b)*vv[-1],1e-21)*1.12))
        graph.legend(fontsize=9);graph.grid(alpha=.2)
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(MaxNLocator(6))
            axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,2)))
        for axis in (graph.xaxis,graph.yaxis):
            axis.set_major_locator(MaxNLocator(4))
            axis.set_major_formatter(FuncFormatter(lambda x,pos:sci(x,2)))
        graph.tick_params(axis="both",labelsize=9)
        target=e/b if b and e/b>0 else None
        status.set_text(d["outcome"]+"   |   "+(r"$v_\mathrm{selektiert}$ = "+sci(target)+" m/s" if target else "Keine eindeutige positive Selektionsgeschwindigkeit"))
        info.set_text(r"$v_0$ = "+sci(v)+" m/s\n"+r"$v$ (momentan) = "+sci(np.linalg.norm(u))+" m/s\n"+r"$|F_\mathrm{el}|$ = "+sci(np.linalg.norm(Fe))+" N\n"+r"$|F_\mathrm{L}|$ = "+sci(np.linalg.norm(Fb))+" N\n"+r"$|F_\mathrm{res}|$ = "+sci(np.linalg.norm(Fe+Fb))+" N")
        fig.canvas.draw_idle()
    def change(_=None):
        if state["busy"]:return
        state.update(cache=None,fraction=0.,exact=None);draw()
    def select(_):
        e,b=sliders[0].val*1000,sliders[1].val*.001
        if not b or not 1e5<=e/b<=5e6:
            notice.set_text("Selektionsgeschwindigkeit nicht im Einstellbereich.");fig.canvas.draw_idle();return
        state["busy"]=True;sliders[2].set_val(e/b);state["busy"]=False
        state.update(cache=None,fraction=0.,exact=e/b)
        notice.set_text("Exakte Selektionsgeschwindigkeit eingestellt.");draw()
    def tick():
        if state["running"]:
            state["fraction"]=min(1.,state["fraction"]+.012)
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
        particle.set_active(0)
        for i,(a,b) in enumerate(zip(checks.get_status(),[True,True,True,False,True])):
            if a!=b:checks.set_active(i)
        state.update(busy=False,cache=None,exact=None);start(None)
    for s in sliders:s.on_changed(change)
    particle.on_clicked(change);checks.on_clicked(draw);match.on_clicked(select)
    play.on_clicked(toggle);restart.on_clicked(start);reset.on_clicked(restore)
    timer=fig.canvas.new_timer(interval=70);timer.add_callback(tick);timer.start()
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
