"""Lorentzkraft und Dreifingerregel – Kursstufe.
Start: python lorentzkraft.py; numpy und matplotlib erforderlich.
Test: python lorentzkraft.py --test
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button, CheckButtons
E=1.602176634e-19
AXES=np.array([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.]])
NAMES=["+x","−x","+y","−y","+z","−z","Keine Kraft"]
PARTICLES={"Elektron":-E,"Proton":E,"Ion (+2e)":2*E,"Ion (−2e)":-2*E}
def direction(theta,phi):
    t,p=np.deg2rad([theta,phi])
    return np.array([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
def force(q,v,B):
    return q*np.cross(v,B)
def test():
    assert np.allclose(force(1,AXES[0],AXES[2]),AXES[4])
    assert np.allclose(force(-1,AXES[0],AXES[2]),AXES[5])
    assert np.linalg.norm(force(1,AXES[0],AXES[1]))==0
    assert np.isclose(np.linalg.norm(force(2,3*AXES[0],4*AXES[2])),24)
    assert np.allclose(direction(90,0),AXES[0])
    print("5 Modelltests bestanden")
def main():
    fig=plt.figure(figsize=(13,8))
    ax=fig.add_axes([.32,.32,.65,.59],projection="3d")
    fig.suptitle("Lorentzkraft und Dreifingerregel",fontsize=18)
    particle=RadioButtons(fig.add_axes([.03,.68,.23,.20]),list(PARTICLES))
    modes=RadioButtons(fig.add_axes([.03,.53,.23,.12]),["Experimentieren","Üben"])
    checks=CheckButtons(fig.add_axes([.03,.43,.23,.07]),["Kraft anzeigen"],[True])
    ans=RadioButtons(fig.add_axes([.03,.13,.23,.27]),NAMES)
    check=Button(fig.add_axes([.03,.065,.105,.045]),"Prüfen")
    new=Button(fig.add_axes([.15,.065,.11,.045]),"Neue Aufgabe")
    reset=Button(fig.add_axes([.03,.01,.23,.04]),"Zurücksetzen")
    specs=[("v / (10⁶ m/s)",0,5,2),("B / mT",0,10,3),
           ("v: Polarwinkel",0,180,90),("v: Azimut",0,360,0),
           ("B: Polarwinkel",0,180,90),("B: Azimut",0,360,90)]
    sliders=[Slider(fig.add_axes([.49,.265-i*.041,.42,.023]),label,lo,hi,valinit=val)
             for i,(label,lo,hi,val) in enumerate(specs)]
    status=fig.text(.32,.935,"",fontsize=11)
    feedback=fig.text(.32,.014,"",fontsize=10)
    rng=np.random.default_rng()
    task=[0,2]; solved=[False]; busy=[False]
    def data():
        q=PARTICLES[particle.value_selected]
        speed,b,vt,vp,bt,bp=[s.val for s in sliders]
        if modes.value_selected=="Üben":
            u,w=AXES[task[0]],AXES[task[1]]
            speed,b=2,3
        else: u,w=direction(vt,vp),direction(bt,bp)
        v=speed*1e6*u; B=b*1e-3*w
        F=force(q,v,B)
        return q,v,B,F
    def draw(_=None):
        if busy[0]: return
        elev,azim=ax.elev,ax.azim
        ax.clear(); ax.view_init(elev=elev,azim=azim)
        q,v,B,F=data()
        practice=modes.value_selected=="Üben"
        show=(solved[0] if practice else checks.get_status()[0])
        for vec,color,label in [(v,"#23834a","v"),(B,"#235fa8","B")]+([(F,"#c93636","F_L")] if show else []):
            norm=np.linalg.norm(vec)
            if norm==0: continue
            if label=="F_L" and norm<1e-28: continue
            u=vec/norm
            ax.quiver(0,0,0,*u,color=color,linewidth=2.8,arrow_length_ratio=.13)
            ax.text(*(u*1.12),label,color=color,fontsize=14)
        ax.scatter([0],[0],[0],color="#333",s=20)
        ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),zlim=(-1.3,1.3),xlabel="x",ylabel="y",zlabel="z")
        ax.set_box_aspect((1,1,1))
        ax.set_title("Mit der Maus drehen – Vektorlängen normiert")
        vn,bn=np.linalg.norm(v),np.linalg.norm(B)
        angle=np.degrees(np.arccos(np.clip(np.dot(v,B)/(vn*bn),-1,1))) if vn*bn else None
        angletext="–" if angle is None else f"{angle:.1f}°"
        hand="Linke Hand" if q<0 else "Rechte Hand"
        status.set_text(f"{hand} | Winkel(v,B): {angletext}"+(f" | F = {np.linalg.norm(F):.3g} N" if show else " | Kraft ausgeblendet"))
        for s in sliders:s.ax.set_visible(not practice)
        ans.ax.set_visible(practice); check.ax.set_visible(practice);new.ax.set_visible(practice)
        checks.ax.set_visible(not practice)
        fig.canvas.draw_idle()
    def fresh(_=None):
        task[:]=rng.integers(0,6,size=2).tolist()
        solved[0]=False;feedback.set_text("Bestimme die Richtung der Lorentzkraft.");draw()
    def verify(_):
        if modes.value_selected!="Üben":return
        F=data()[3]; norm=np.linalg.norm(F)
        correct=6 if norm<1e-28 else int(np.argmax(AXES@(F/norm)))
        if ans.value_selected==NAMES[correct]:
            solved[0]=True;feedback.set_text("Richtig! Die Lorentzkraft wird eingeblendet.",color="#23834a")
        else:
            feedback.set_text("Noch nicht richtig. Prüfe Ladungsvorzeichen und Handregel.",color="#c93636")
        draw()
    def switch(_):
        feedback.set_text("")
        if modes.value_selected=="Üben":fresh()
        else:draw()
    def changed_particle(_):
        solved[0]=False;feedback.set_text("");draw()
    def restore(_):
        busy[0]=True
        for s in sliders:s.reset()
        particle.set_active(0);modes.set_active(0)
        if not checks.get_status()[0]:checks.set_active(0)
        busy[0]=False;solved[0]=False;feedback.set_text("");ax.view_init(25,-55);draw()
    for s in sliders:s.on_changed(draw)
    particle.on_clicked(changed_particle);modes.on_clicked(switch);checks.on_clicked(draw)
    check.on_clicked(verify);new.on_clicked(fresh);reset.on_clicked(restore)
    draw();plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:test()
    else:main()
