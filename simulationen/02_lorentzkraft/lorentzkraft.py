"""Lorentzkraft und Dreifingerregel – Kursstufe.
Start: python lorentzkraft.py (numpy, matplotlib).
Test: python lorentzkraft.py --test
"""
import sys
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

from matplotlib.widgets import Slider, RadioButtons, Button, CheckButtons
E=1.602176634e-19
AXES=np.array([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.]])
NAMES=["+$x$","−$x$","+$y$","−$y$","+$z$","−$z$","Keine Kraft"]
PARTICLES={"Elektron":-E,"Proton":E,"Ion (+2$e$)":2*E,"Ion (−2$e$)":-2*E}
def force(q,v,B):
    return q*np.cross(v,B)
def magnitude(q,v,B,alpha):
    return abs(q)*np.asarray(v)*np.asarray(B)*np.sin(np.deg2rad(alpha))
def answer(q,u,w):
    F=force(np.sign(q),AXES[u],AXES[w])
    return 6 if not np.any(F) else int(np.argmax(AXES@F))
def test():
    assert answer(E,0,2)==4
    assert answer(-E,0,2)==5
    for q in (-E,E):
        for i in range(6):
            assert answer(q,i,i)==6 and answer(q,i,i^1)==6
            for j in range(6):
                a=answer(q,i,j)
                if i//2!=j//2:
                    assert a<6 and np.dot(AXES[a],AXES[i])==0 and np.dot(AXES[a],AXES[j])==0
    assert np.isclose(magnitude(E,2e6,3e-3,90)/E,6000)
    assert np.isclose(magnitude(E,2e6,3e-3,30)/E,3000)
    assert abs(magnitude(E,2e6,3e-3,180))<1e-29
    print("Modelltests bestanden")
def main():
    fig=plt.figure(figsize=(13,8))
    fig.suptitle("Lorentzkraft und Dreifingerregel – Kursstufe",fontsize=17,y=.985)
    ax=fig.add_axes([.32,.19,.64,.61],projection="3d")
    graph=fig.add_axes([.63,.43,.32,.34])
    sketch=fig.add_axes([.29,.40,.31,.34],projection="3d")
    particle=RadioButtons(fig.add_axes([.035,.655,.23,.15]),list(PARTICLES))
    fig.text(.035,.82,"Teilchenart",weight="bold")
    modes=["Dreifingerregel","Übungsmodus","Betrag der Lorentzkraft"]
    buttons=[Button(fig.add_axes([.035+i*.315,.88,.30,.045]),m) for i,m in enumerate(modes)]
    vr=RadioButtons(fig.add_axes([.035,.32,.105,.29]),NAMES[:6],active=0)
    br=RadioButtons(fig.add_axes([.16,.32,.105,.29]),NAMES[:6],active=2)
    vl=fig.text(.035,.625,"Richtung $v$",color="#23834a",weight="bold")
    bl=fig.text(.16,.625,"Richtung $B$",color="#235fa8",weight="bold")
    checks=CheckButtons(fig.add_axes([.035,.225,.23,.065]),["Kraft anzeigen"],[True])
    ans=RadioButtons(fig.add_axes([.035,.32,.23,.29]),NAMES)
    al=fig.text(.035,.625,"Richtung der Kraft",weight="bold")
    check=Button(fig.add_axes([.035,.245,.105,.047]),"Prüfen")
    new=Button(fig.add_axes([.15,.245,.115,.047]),"Neue Aufgabe")
    reset=Button(fig.add_axes([.035,.035,.23,.055]),"Zurücksetzen")
    specs=[("$v$ / (10⁶ m/s)",0,5,2,.1),("$B$ / mT",0,10,3,.1),("Winkel $\\alpha$ / °",0,180,90,1)]
    sliders=[Slider(fig.add_axes([.52,.29-i*.065,.39,.027]),label,lo,hi,valinit=val,valstep=step)
             for i,(label,lo,hi,val,step) in enumerate(specs)]
    plotnames=["$F$ gegen $v$","$F$ gegen $B$","$F$ gegen $\\alpha$"]
    plots=RadioButtons(fig.add_axes([.035,.40,.23,.17]),plotnames,active=2)
    pl=fig.text(.035,.59,"Diagramm",weight="bold")
    status=fig.text(.32,.835,"",fontsize=11)
    feedback=fig.text(.32,.12,"",fontsize=11,wrap=True)
    formula=fig.text(.40,.075,r"$F_{\mathrm{L}}=|q|\,v\,B\,\sin\alpha$",fontsize=17)
    mode=[0];task=[0,2];solved=[False];busy=[False];rng=np.random.default_rng()
    # Auch beim ersten Zeichnen keine Hintergrundkopien überlappender Widgets.
    for widget in (particle,vr,br,ans,checks,plots):
        if hasattr(widget,"_useblit"):widget._useblit=False
    for slider in sliders:
        slider._format = lambda value: de(value)
        slider.valtext.set_text(de(slider.val))
    def set_feedback(message,color="#333333"):
        feedback.set_text(message)
        feedback.set_color(color)
    def visible(widget, show):
        widget.ax.set_visible(show)
        # RadioButtons.set_active selects an option; use eventson for inactive widgets.
        widget.eventson=show
        widget.active=show
        # Blitting-Caches überlappender Widgets nicht wiederverwenden.
        if hasattr(widget,"_useblit"):widget._useblit=False
        widget.ax.set_zorder(2 if show else -2)
    def set_visibility():
        direction=mode[0]==0; practice=mode[0]==1; amount=mode[0]==2
        for widget in (vr,br,checks):visible(widget,direction)
        for t in (vl,bl):t.set_visible(direction)
        for widget in (ans,check,new):visible(widget,practice)
        al.set_visible(practice)
        for widget in [plots,*sliders]:visible(widget,amount)
        pl.set_visible(amount);formula.set_visible(amount)
        ax.set_visible(not amount);graph.set_visible(amount);sketch.set_visible(amount)
        for j,b in enumerate(buttons):
            b.color="#cbdff5" if j==mode[0] else "#eeeeee"
            b.hovercolor="#dce8f4";b.ax.set_facecolor(b.color)
    def draw(_=None):
        if busy[0]:return
        set_visibility()
        q=PARTICLES[particle.value_selected]
        hand="Linke Hand" if q<0 else "Rechte Hand"
        if mode[0]==2:
            speed,b,alpha=[s.val for s in sliders]
            F=float(magnitude(q,speed*1e6,b*1e-3,alpha))
            p=plotnames.index(plots.value_selected)
            x=np.linspace(0,[5,10,180][p],181)
            if p==0:y=magnitude(q,x*1e6,b*1e-3,alpha)
            elif p==1:y=magnitude(q,speed*1e6,x*1e-3,alpha)
            else:y=magnitude(q,speed*1e6,b*1e-3,x)
            current=[speed,b,alpha][p]
            graph.clear();graph.plot(x,y/1e-16,color="#c93636",lw=2)
            graph.plot(current,F/1e-16,"o",color="#c93636")
            graph.axvline(current,color="#777",ls="--",lw=1)
            graph.set(xlim=(0,x[-1]),ylim=(0,max(.1,float(np.max(y/1e-16))*1.12)),
                      xlabel=["$v$ / (10⁶ m/s)","$B$ / mT","$\\alpha$ / °"][p],ylabel=r"$F_{\mathrm{L}}$ / ($10^{-16}$ N)")
            german_ticks(graph)
            graph.grid(alpha=.25)
            # Gemeinsame physikalische Situation: v entlang x, B in xy-Ebene.
            theta=np.deg2rad(alpha)
            vvec=np.array([speed/5,0.,0.])
            bvec=(b/10)*np.array([np.cos(theta),np.sin(theta),0.])
            fvec=force(q,vvec,bvec)/(2*E)
            elev,azim=sketch.elev,sketch.azim
            sketch.clear();sketch.view_init(elev=elev,azim=azim)
            for vec,color,label in [(vvec,"#23834a","$v$"),(bvec,"#235fa8","$B$"),(fvec,"#c93636",r"$F_{\mathrm{L}}$")]:
                if np.linalg.norm(vec)<1e-12:continue
                sketch.quiver(0,0,0,*vec,color=color,linewidth=2.5,arrow_length_ratio=.18)
                sketch.text(*(vec*1.1),label,color=color,fontsize=12)
            sketch.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),zlim=(-1.1,1.1),xlabel="$x$",ylabel="$y$",zlabel="$z$")
            sketch.set_box_aspect((1,1,1));sketch.set_xticks([]);sketch.set_yticks([]);sketch.set_zticks([])
            sketch.set_title(f"Vektoren ($\\alpha$ = {alpha:.0f}°)",fontsize=10,pad=2)
            sketch.scatter([0],[0],[0],s=15,color="#333")
            status.set_text(f"Betrag der Lorentzkraft: {scientific_de(F)} N")
            set_feedback("Pfeile: je Größe eigener Maßstab. Verändere jeweils eine Größe.","#333333")
        else:
            practice=mode[0]==1
            u,w=task if practice else [NAMES.index(vr.value_selected),NAMES.index(br.value_selected)]
            a,c=AXES[u],AXES[w]; F=force(np.sign(q),a,c)
            show=solved[0] if practice else checks.get_status()[0]
            elev,azim=ax.elev,ax.azim
            ax.clear();ax.view_init(elev=elev,azim=azim)
            # Unterschiedliche rein grafische Längen, damit auch parallele Pfeile sichtbar bleiben.
            items=[(a,"#23834a","$v$",1.),(c,"#235fa8","$B$",.78)]
            if show:items.append((F,"#c93636",r"$F_{\mathrm{L}}$",1.))
            for vec,color,label,length in items:
                norm=np.linalg.norm(vec)
                if norm==0:continue
                z=vec/norm*length
                ax.quiver(0,0,0,*z,color=color,linewidth=2.8,arrow_length_ratio=.14)
                ax.text(*(z*1.12),label,color=color,fontsize=15)
            ax.scatter([0],[0],[0],color="#333",s=20)
            ax.set(xlim=(-1.25,1.25),ylim=(-1.25,1.25),zlim=(-1.25,1.25),xlabel="$x$",ylabel="$y$",zlabel="$z$")
            ax.set_box_aspect((1,1,1))
            ax.set_title("Mit der Maus drehen – Pfeile zeigen Richtungen")
            suffix=(" | Kraft: "+NAMES[answer(q,u,w)]) if show else " | Kraft ausgeblendet"
            status.set_text(hand+suffix)
            if not practice:set_feedback("Daumen: $v$   ·   Zeigefinger: $B$   ·   Mittelfinger: Kraft","#333333")
        fig.canvas.draw_idle()
    def fresh(_=None):
        task[:]=rng.integers(0,6,size=2).tolist()
        solved[0]=False;set_feedback("Bestimme die Richtung der Lorentzkraft.","#333333");draw()
    def switch(j):
        if busy[0]:return
        mode[0]=j
        if j==1:fresh()
        else:draw()
    def verify(_):
        if mode[0]!=1:return
        correct=answer(PARTICLES[particle.value_selected],*task)
        solved[0]=ans.value_selected==NAMES[correct]
        set_feedback("Richtig! "+("Es wirkt keine Lorentzkraft." if correct==6 else "Die Kraft wird eingeblendet.") if solved[0] else "Noch nicht richtig. Prüfe Ladungsvorzeichen und Handregel.","#23834a" if solved[0] else "#c93636")
        draw()
    def changed_particle(_):
        if busy[0]:return
        solved[0]=False
        if mode[0]==1:set_feedback("Bestimme die Richtung der Lorentzkraft.","#333333")
        draw()
    def restore(_):
        busy[0]=True
        particle.set_active(0);vr.set_active(0);br.set_active(2);plots.set_active(2)
        for s in sliders:s.reset()
        if not checks.get_status()[0]:checks.set_active(0)
        busy[0]=False;mode[0]=0;solved[0]=False;ax.view_init(25,-55);draw()
    for j,b in enumerate(buttons):b.on_clicked(lambda _,j=j:switch(j))
    for widget in (vr,br,checks,plots):widget.on_clicked(draw)
    for s in sliders:s.on_changed(draw)
    particle.on_clicked(changed_particle);check.on_clicked(verify);new.on_clicked(fresh);reset.on_clicked(restore)
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
