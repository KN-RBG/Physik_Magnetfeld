"""Magnetfelder und Feldlinien – Physik Kursstufe.
Start: python magnetfelder.py; benötigt numpy und matplotlib.
Koordinaten in m, B in T. Magnet: idealisiertes Dipolmodell außerhalb des Körpers.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

def de(value, digits=3):
    return format(value, f'.{digits}g').replace('.', ',') if value == 0 or 0.001 <= abs(value) < 10000 else scientific_de(value, digits)

def scientific_de(value, digits=3):
    if value == 0: return '0'
    mantissa, exponent = format(value, f'.{digits-1}e').split('e')
    return mantissa.replace('.', ',') + ' · 10' + str(int(exponent)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))

def german_ticks(axis):
    for a in (axis.xaxis, axis.yaxis):
        a.set_major_formatter(mticker.FuncFormatter(lambda x, pos: de(x)))
    if hasattr(axis, 'zaxis'):
        axis.zaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: de(x)))

from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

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

def flux_parts(mode,x,y,d,N):
    """Flussfunktionen pro Quelle bei Einheitsstrom/-stärke.
    Konturlinien sind Feldlinien in der jeweiligen Symmetrieebene.
    """
    def w(x0):
        return -MU0/(2*np.pi)*np.log(np.maximum(np.hypot(x-x0,y),.012))
    def m(x0):
        return 2e-8*y*y/np.maximum(np.hypot(x-x0,y),.025)**3
    def l(x0):
        R=.36
        a=np.zeros_like(x)
        n=100
        for t in np.arange(n)*2*np.pi/n:
            c=np.cos(t)
            r=np.sqrt(np.maximum((x-x0)**2+y*y+R*R-2*y*R*c,.008**2))
            a+=R*c/r
        return y*MU0/(4*np.pi)*(2*np.pi/n)*a
    if mode==MODES[0]: return [m(0)]
    if mode==MODES[1]: return [m(-d/2),m(d/2)]
    if mode==MODES[2]: return [w(0)]
    if mode==MODES[3]: return [w(-d/2),w(d/2)]
    if mode==MODES[4]: return [l(0)]
    return [l(z) for z in np.linspace(-d/2,d/2,int(N))]

def contour_lines(ax,X,Y,psi,bx,by,color,nlevels=17,lw=.9):
    finite=psi[np.isfinite(psi)]
    if not len(finite) or np.ptp(finite)<1e-18: return
    levels=np.unique(np.quantile(finite,np.linspace(.045,.97,nlevels)))
    cs=ax.contour(X,Y,psi,levels=levels,colors=[color],linewidths=lw,alpha=.85)
    # Pfeile entlang der Konturen; Orientierung mit lokalem B abgleichen.
    for segments in cs.allsegs:
        for seg in segments:
            if len(seg)<5: continue
            ds=np.linalg.norm(np.diff(seg,axis=0),axis=1)
            arc=np.r_[0,np.cumsum(ds)]
            if arc[-1]<.14: continue
            for frac in ([.3,.7] if arc[-1]>2 else [.5]):
                j=min(len(seg)-2,max(1,np.searchsorted(arc,frac*arc[-1])))
                p=seg[j]; tangent=seg[j+1]-seg[j-1]
                ix=np.argmin(abs(X[0]-p[0])); iy=np.argmin(abs(Y[:,0]-p[1]))
                b=np.array([bx[iy,ix],by[iy,ix]])
                norm=np.linalg.norm(tangent)
                if not np.all(np.isfinite(b)) or np.linalg.norm(b)<1e-18 or norm==0: continue
                tangent=tangent/norm*np.sign(np.dot(tangent,b))
                ax.add_patch(FancyArrowPatch(p-.045*tangent,p+.045*tangent,
                    arrowstyle="-|>",mutation_scale=9,color=color,lw=lw,zorder=3))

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
    grid=np.linspace(-1.6,1.6,121); X,Y=np.meshgrid(grid,grid)
    radio=RadioButtons(fig.add_axes([.02,.52,.24,.34]),MODES)
    checks=CheckButtons(fig.add_axes([.02,.30,.24,.19]),["Feldlinien","Feldvektoren","Einzelfelder","Kompass"],[True,False,False,True])
    I=Slider(fig.add_axes([.43,.23,.47,.025]),"$I$ / A bzw. Magnetstärke",-5,5,valinit=2)
    ratio=Slider(fig.add_axes([.43,.18,.47,.025]),"Quelle 2 / Quelle 1",-1,1,valinit=1)
    dist=Slider(fig.add_axes([.43,.13,.47,.025]),"Abstan$d$ / Länge (m)",.75,2,valinit=1.2)
    turns=Slider(fig.add_axes([.43,.08,.47,.025]),"Windungen",2,20,valinit=8,valstep=1)
    for slider in (I,ratio,dist,turns):
        slider._format = lambda value: de(value)
        slider.valtext.set_text(de(slider.val))
    reset=Button(fig.add_axes([.04,.025,.17,.055]),"Zurücksetzen")
    probe=[.8,.65]
    def args(): return radio.value_selected,I.val,ratio.val,dist.val,int(turns.val)
    cache={}
    artists={}
    dragging=[False]
    dirty=[False]
    def draw():
        mode,i,k,d,n=args()
        key=(mode,d,n)
        if cache.get('key')!=key:
            cache.update(key=key,parts=components(mode,X,Y,1,1,d,n),flux=flux_parts(mode,X,Y,d,n))
        weights=[i,i*k] if mode in (MODES[1],MODES[3]) else [i]*len(cache['parts'])
        parts=[(a*w,b*w) if w else (np.zeros_like(a),np.zeros_like(b)) for (a,b),w in zip(cache['parts'],weights)]
        flux=[p*w for p,w in zip(cache['flux'],weights)]
        bx,by=total(parts)
        artists.clear()
        mag=np.hypot(bx,by); valid=np.isfinite(mag)&(mag>1e-18)
        ax.clear()
        lines,vectors,individual,compass=checks.get_status()
        if lines and valid.any():
            contour_lines(ax,X,Y,np.sum(flux,axis=0),bx,by,"#245d9b")
        if individual and len(parts)>1:
            for j,(a,b) in enumerate(parts):
                if np.any(np.isfinite(a)&(np.hypot(a,b)>1e-18)):
                    contour_lines(ax,X,Y,flux[j],a,b,["#cb7330","#44966b"][j%2],nlevels=7,lw=.65)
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
            artists["circle"]=ax.add_patch(Circle(probe,.13,facecolor="white",edgecolor="#555",alpha=.85,zorder=7))
            artists["south"],=ax.plot([],[],color="#437bc1",lw=3,zorder=8)
            artists["north"]=ax.add_patch(FancyArrowPatch(probe,probe,arrowstyle="-|>",mutation_scale=14,color="#cf4444",lw=2,zorder=9))
            artists["label"]=ax.text(.02,.98,"",transform=ax.transAxes,va="top")
            update_probe(False)
        ax.set(xlim=(-1.6,1.6),ylim=(-1.6,1.6),aspect="equal",xlabel="$x$ / m",ylabel="$y$ / m")
        ax.set_title(("Querschnitt senkrecht zum Leiter" if mode in MODES[2:4] else "Längsschnitt / Symmetrieebene")+" – Kompass ziehen")
        german_ticks(ax)
        ax.grid(alpha=.15)
        fig.canvas.draw_idle()
    def update_probe(refresh=True):
        if not artists: return
        mode,i,k,d,n=args()
        # Bilineare Interpolation des bereits berechneten Feldes.
        px,py=probe
        ix=int(np.clip(np.searchsorted(grid,px)-1,0,len(grid)-2))
        iy=int(np.clip(np.searchsorted(grid,py)-1,0,len(grid)-2))
        tx=(px-grid[ix])/(grid[ix+1]-grid[ix]); ty=(py-grid[iy])/(grid[iy+1]-grid[iy])
        weights=[i,i*k] if mode in (MODES[1],MODES[3]) else [i]*len(cache['parts'])
        def interp(field):
            return ((1-tx)*(1-ty)*field[iy,ix]+tx*(1-ty)*field[iy,ix+1]+
                    (1-tx)*ty*field[iy+1,ix]+tx*ty*field[iy+1,ix+1])
        a,b=[sum(w*interp(part[j]) for w,part in zip(weights,cache['parts']) if w) for j in (0,1)]
        length=np.hypot(a,b)
        artists["circle"].center=tuple(probe)
        good=np.isfinite(length) and length>1e-18
        for name in ("south","north"): artists[name].set_visible(good)
        if good:
            dx,dy=.12*a/length,.12*b/length
            artists["south"].set_data([px-dx,px],[py-dy,py])
            artists["north"].set_positions((px,py),(px+dx,py+dy))
        artists["label"].set_text(f"$B$ = {de(length*1e6)} µT" if good else "$B$ = 0 / nicht definiert")
        if refresh: fig.canvas.draw_idle()
    def click(event):
        if event.inaxes==ax and event.button==1 and artists and event.xdata is not None:
            if np.hypot(event.xdata-probe[0],event.ydata-probe[1])<.18:
                dragging[0]=True
            else:
                probe[:]=[event.xdata,event.ydata]; update_probe()
    def motion(event):
        if dragging[0] and event.inaxes==ax and event.xdata is not None:
            probe[:]=[event.xdata,event.ydata]; update_probe()
    def release(event):
        dragging[0]=False
        if dirty[0]:
            dirty[0]=False; draw()
    def clear(event):
        I.reset(); ratio.reset(); dist.reset(); turns.reset(); radio.set_active(0); probe[:]=[.8,.65]; dirty[0]=False; draw()
    def slider_changed(_):
        dirty[0]=True
    for slider in [I,ratio,dist,turns]: slider.on_changed(slider_changed)
    radio.on_clicked(lambda _:draw()); checks.on_clicked(lambda _:draw())
    reset.on_clicked(clear)
    fig.canvas.mpl_connect("button_press_event",click)
    fig.canvas.mpl_connect("motion_notify_event",motion)
    fig.canvas.mpl_connect("button_release_event",release)
    draw(); plt.show()

if __name__=="__main__":
    import sys
    if "--test" in sys.argv: self_test()
    else: main()
