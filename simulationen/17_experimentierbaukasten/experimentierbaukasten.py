"""Experimentierbaukasten: geladene Teilchen in elektrischen und magnetischen Feldern.
Klassisches 2D-Modell, E in der Ebene, B senkrecht zur Ebene.
Rechteckige Feldbereiche, additive Überlagerung, Boris-Integrator mit
kleinen Zeitschritten; ideal scharfe Feldgrenzen. numpy, matplotlib.
--test: Modelltests.
"""
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
from dataclasses import dataclass

QE=1.602176634e-19
ME=9.1093837139e-31
MP=1.67262192369e-27
PARTICLES={"Elektron":(-QE,ME),"Proton":(QE,MP),"Alpha-Teilchen":(2*QE,6.6446573357e-27)}
COLORS=["#2475bd","#8853ad","#ce8030"]
GREEN="#268953"
RED="#cc4040"
LIMIT=.24

def de(v,n=2):
    if not np.isfinite(v):return "–"
    return f"{v:.{n}f}".rstrip("0").rstrip(".").replace(".",",") if n else f"{v:.0f}"

def sci(v,n=3):
    if v==0:return "0"
    ex=int(np.floor(np.log10(abs(v))))
    a=round(v/10**ex,n)
    if abs(a)>=10:a/=10;ex+=1
    return de(a,n)+" · 10"+str(ex).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))

@dataclass
class Region:
    x:float
    y:float
    width:float
    height:float
    Ex:float
    Ey:float
    B:float
    active:bool=True

def fields(pos,regions):
    x,y=pos
    ex=ey=b=0.
    for r in regions:
        if r.active and abs(x-r.x)<=r.width/2 and abs(y-r.y)<=r.height/2:
            ex+=r.Ex;ey+=r.Ey;b+=r.B
    return np.array([ex,ey]),b

def push(v,E,B,q,m,dt):
    # q v x B, with positive B pointing out of the plane.
    vm=v+q*E/m*dt/2
    t=q*B/m*dt/2
    s=2*t/(1+t*t)
    vp=vm+np.array([vm[1],-vm[0]])*t
    vv=vm+np.array([vp[1],-vp[0]])*s
    return vv+q*E/m*dt/2

def simulate(q,m,pos,vel,regions,duration=2e-6,max_steps=180000):
    """Adaptive step by angular rotation and distance, midpoint field sampling.
    Stop at scene boundary or numerical step cap. Boundary events are approximate.
    """
    p=np.asarray(pos,dtype=float);v=np.asarray(vel,dtype=float)
    t=0.;ts=[t];ps=[p.copy()];vs=[v.copy()]
    active=[r for r in regions if r.active]
    bmax=sum(abs(r.B) for r in active)
    emax=sum(np.hypot(r.Ex,r.Ey) for r in active)
    wmax=abs(q)*bmax/m
    amax=abs(q)*emax/m
    spatial=min([.0008]+[min(r.width,r.height)/80 for r in active])
    status="Beobachtungszeit erreicht"
    for _ in range(max_steps):
        if t>=duration:break
        speed=np.linalg.norm(v)
        dt=min(duration-t,duration/1200,.035/max(wmax,1e-30),
               spatial/max(speed,1.),np.sqrt(2*spatial/max(amax,1e-30)))
        E,B=fields(p+v*dt/2,regions)
        vn=push(v,E,B,q,m,dt)
        pn=p+(v+vn)*dt/2
        t+=dt
        p,v=pn,vn
        ts.append(t);ps.append(p.copy());vs.append(v.copy())
        if np.max(np.abs(p))>=LIMIT:
            status="Teilchen verlässt Zeichenbereich";break
        if np.linalg.norm(v)>.12*299792458:
            status="Klassisches Modell: Geschwindigkeit zu hoch";break
    else:status="Numerische Schrittgrenze erreicht"
    ts=np.asarray(ts);ps=np.asarray(ps);vs=np.asarray(vs)
    # Downsample only for rendering, retaining endpoints.
    ix=np.unique(np.r_[np.arange(0,len(ts),max(1,len(ts)//10000)),len(ts)-1])
    ts,ps,vs=ts[ix],ps[ix],vs[ix]
    es=[];bs=[]
    for p in ps:
        ef,bf=fields(p,regions);es.append(ef);bs.append(bf)
    es=np.asarray(es);bs=np.asarray(bs)
    Fe=q*es;Fb=q*np.column_stack((vs[:,1]*bs,-vs[:,0]*bs))
    return dict(t=ts,p=ps,v=vs,Fe=Fe,Fb=Fb,a=(Fe+Fb)/m,
                K=.5*m*np.sum(vs*vs,axis=1),status=status)

def tests():
    q,m=QE,MP
    rr=Region(0,0,.4,.4,1000,0,0)
    E,B=fields([0,0],[rr,Region(0,0,.2,.2,0,500,.01)])
    assert np.allclose(E,[1000,500]) and B==.01
    assert np.allclose(fields([.3,0],[rr])[0],0)
    rr.active=False;assert np.allclose(fields([0,0],[rr])[0],0)
    v=np.array([1e5,0.])
    assert np.allclose(push(v,np.zeros(2),0,q,m,1e-9),v)
    vn=push(v,np.zeros(2),.01,q,m,1e-8)
    assert vn[1]<0
    assert np.isclose(np.linalg.norm(vn),np.linalg.norm(v))
    assert push(v,np.zeros(2),.01,-q,m,1e-8)[1]>0
    assert np.allclose(push(v,np.array([0,1000]),.01,q,m,1e-8),v)
    d=simulate(q,m,[0,0],v,[],duration=1e-6)
    assert np.allclose(d["p"][-1],[.1,0])
    d=simulate(q,m,[0,0],v,[Region(0,0,.4,.4,1000,0,0)],duration=1e-7)
    assert np.isclose(d["v"][-1,0],1e5+q*1000/m*1e-7,rtol=1e-6)
    d=simulate(q,m,[0,0],v,[Region(0,0,.4,.4,0,0,.01)],duration=1e-6)
    assert np.allclose(d["K"]/d["K"][0],1,rtol=1e-9)
    print("11 Modelltests bestanden")

PRESETS={
    "Wien-Filter":([Region(0,0,.24,.14,0,1000,.001),Region(.12,0,.12,.20,0,0,.005,False),Region(0,0,.18,.18,0,0,0,False)],"Elektron",[-.18,0],1e6,0),
    "Elektrisches Querfeld":([Region(0,0,.24,.16,0,500,0),Region(.12,0,.12,.20,0,0,0,False),Region(0,0,.18,.18,0,0,0,False)],"Elektron",[-.18,0],2e6,0),
    "Magnetische Ablenkung":([Region(.025,0,.30,.40,0,0,.001),Region(0,0,.2,.2,0,0,0,False),Region(0,0,.2,.2,0,0,0,False)],"Proton",[-.18,0],1e5,0),
    "Zwei Feldbereiche":([Region(-.10,0,.12,.24,1000,0,0),Region(.10,0,.15,.30,0,0,.02),Region(0,0,.20,.20,0,0,0,False)],"Proton",[-.20,0],1e5,0),
    "Freier Versuch":([Region(0,0,.16,.16,0,500,0,False),Region(0,0,.16,.16,0,0,.001,False),Region(0,0,.16,.16,0,-500,0,False)],"Elektron",[-.20,0],1e6,0)
}

class GermanSlider(Slider):
    def _format(self,value):return de(value,2)

def main():
    fig=plt.figure(figsize=(17,10))
    fig.suptitle("Experimentierbaukasten – Teilchen in elektrischen und magnetischen Feldern",fontsize=17,y=.98)
    ax=fig.add_axes([.055,.43,.42,.46])
    graph=fig.add_axes([.55,.61,.41,.25])
    read=fig.text(.55,.575,"",fontsize=10,va="top",linespacing=1.35)
    status=fig.text(.055,.935,"",fontsize=10,weight="bold")
    note=fig.text(.04,.012,"Felder mit linker Maustaste verschieben; Startpunkt über Mausmodus setzen. Danach Berechnen / Start.",fontsize=9)
    fig.text(.035,.365,"Versuchsanordnung",weight="bold")
    preset=RadioButtons(fig.add_axes([.035,.225,.18,.13]),list(PRESETS))
    fig.text(.035,.205,"Teilchenart",weight="bold")
    particle=RadioButtons(fig.add_axes([.035,.115,.18,.08]),list(PARTICLES)+["Benutzerdefiniert"])
    fig.text(.24,.365,"Startbedingungen",weight="bold")
    start_specs=[(r"$x_0$ / cm",-23,23,-18,.5),(r"$y_0$ / cm",-23,23,0,.5),
                 (r"$v_0$ / ($10^5$ m/s)",.1,50,10,.1),(r"$\alpha$ / °",-180,180,0,5),
                 (r"$t_\mathrm{max}$ / µs",.05,10,2,.05),
                 (r"$q$ / $e$",-3,3,1,.1),(r"$m$ / $m_\mathrm{e}$",1,10000,1836,1)]
    start=[]
    for i,(label,lo,hi,val,step) in enumerate(start_specs):
        yy=.334-i*.035
        fig.text(.24,yy+.008,label,fontsize=9,va="center")
        start.append(GermanSlider(fig.add_axes([.33,yy,.17,.018]),"",lo,hi,valinit=val,valstep=step))
    fig.text(.56,.365,"Feldbereich",weight="bold")
    region_choice=RadioButtons(fig.add_axes([.56,.30,.13,.06]),["1","2","3"])
    enabled=CheckButtons(fig.add_axes([.71,.303,.14,.045]),["Bereich aktiv"],[True])
    region_specs=[(r"$x$ / cm",-23,23,0,.5),(r"$y$ / cm",-23,23,0,.5),
                  ("Breite / cm",2,48,24,.5),("Höhe / cm",2,48,14,.5),
                  (r"$E_x$ / (V/m)",-5000,5000,0,25),(r"$E_y$ / (V/m)",-5000,5000,1000,25),
                  (r"$B_z$ / mT",-100,100,1,.1)]
    controls=[]
    for i,(label,lo,hi,val,step) in enumerate(region_specs):
        yy=.265-i*.026
        fig.text(.56,yy+.007,label,fontsize=9,va="center")
        controls.append(GermanSlider(fig.add_axes([.68,yy,.16,.017]),"",lo,hi,valinit=val,valstep=step))
    fig.text(.88,.365,"Diagramm",weight="bold")
    mode=RadioButtons(fig.add_axes([.87,.22,.115,.13]),["Geschwindigkeit","Beschleunigung","Energie"])
    checks=CheckButtons(fig.add_axes([.87,.115,.12,.09]),["Gesamte Bahn","Kraftvektoren","Feldsymbole"],[True,True,True])
    calc=Button(fig.add_axes([.035,.045,.14,.035]),"Berechnen / Start")
    play=Button(fig.add_axes([.19,.045,.12,.035]),"Pause")
    restart=Button(fig.add_axes([.325,.045,.12,.035]),"Neu starten")
    mouse=RadioButtons(fig.add_axes([.47,.025,.20,.078]),["Startpunkt setzen","Feld zeichnen","Feld verschieben"],active=2)
    delete=Button(fig.add_axes([.71,.075,.14,.027]),"Feld löschen")
    new=Button(fig.add_axes([.56,.405,.16,.032]),"Neues Feld")
    edit=Button(fig.add_axes([.73,.405,.13,.032]),"Feld bearbeiten")
    save=Button(fig.add_axes([.70,.045,.12,.035]),"Versuch speichern")
    load=Button(fig.add_axes([.84,.045,.12,.035]),"Versuch laden")
    state=dict(regions=[],busy=False,dirty=True,data=None,fraction=0.,running=False,drag=None,preview=None,pending=None)
    def selected():return int(region_choice.value_selected)-1
    def field_dialog(existing=None):
        import tkinter as tk
        from tkinter import ttk,messagebox
        # Reuse the TkAgg window rather than creating a second Tk interpreter.
        parent=getattr(fig.canvas.manager,"window",None)
        own_root=not isinstance(parent,tk.Misc)
        root=tk.Tk() if own_root else parent
        if own_root:root.withdraw()
        win=tk.Toplevel(root);win.title("Feld konfigurieren")
        if not own_root:win.transient(root)
        win.resizable(False,False)
        result=[]
        is_e=existing is None or bool(existing.Ex or existing.Ey) or not existing.B
        is_b=existing is not None and bool(existing.B)
        kind=tk.StringVar(master=win,value="E + B" if is_e and is_b else "E" if is_e else "B")
        strength=tk.StringVar(master=win,value=de(np.hypot(existing.Ex,existing.Ey) if existing else 1000))
        angle=tk.StringVar(master=win,value=de(np.degrees(np.arctan2(existing.Ey,existing.Ex)) if existing else 90))
        mag=tk.StringVar(master=win,value=de(abs(existing.B)*1000 if existing and existing.B else 1))
        direction=tk.StringVar(master=win,value="In die Zeichenebene (⊗)" if existing and existing.B<0 else "Aus der Zeichenebene (⊙)")
        frm=ttk.Frame(win,padding=16);frm.pack(fill="both",expand=True)
        ttk.Label(frm,text="Feldart").grid(row=0,column=0,sticky="w")
        for i,k in enumerate(["E","B","E + B"]):
            ttk.Radiobutton(frm,text={"E":"Elektrisches Feld","B":"Magnetfeld","E + B":"Beide Felder"}[k],value=k,variable=kind).grid(row=i+1,column=0,columnspan=2,sticky="w")
        ee=ttk.LabelFrame(frm,text="Elektrisches Feld",padding=8)
        ee.grid(row=4,column=0,columnspan=2,sticky="ew",pady=8)
        ttk.Label(ee,text="E / (V/m)").grid(row=0,column=0,sticky="w")
        ttk.Entry(ee,textvariable=strength,width=16).grid(row=0,column=1)
        ttk.Label(ee,text="Richtung α / °").grid(row=1,column=0,sticky="w")
        ttk.Entry(ee,textvariable=angle,width=16).grid(row=1,column=1)
        ttk.Label(ee,text="0° →   90° ↑   180° ←   −90° ↓").grid(row=2,column=0,columnspan=2)
        bb=ttk.LabelFrame(frm,text="Magnetfeld",padding=8)
        bb.grid(row=5,column=0,columnspan=2,sticky="ew",pady=8)
        ttk.Label(bb,text="B / mT").grid(row=0,column=0,sticky="w")
        ttk.Entry(bb,textvariable=mag,width=16).grid(row=0,column=1)
        ttk.Combobox(bb,textvariable=direction,state="readonly",values=["Aus der Zeichenebene (⊙)","In die Zeichenebene (⊗)"],width=29).grid(row=1,column=0,columnspan=2)
        def visibility(*_):
            if kind.get() in ("E","E + B"):ee.grid()
            else:ee.grid_remove()
            if kind.get() in ("B","E + B"):bb.grid()
            else:bb.grid_remove()
        kind.trace_add("write",visibility);visibility()
        def accept():
            try:
                ex=ey=b=0.
                if kind.get() in ("E","E + B"):
                    v=float(strength.get().replace(",","."))
                    a=float(angle.get().replace(",","."))*np.pi/180
                    if not np.isfinite(v) or not np.isfinite(a) or not 0<v<=5000:raise ValueError("E muss zwischen 0 und 5000 V/m liegen (größer als 0).")
                    ex,ey=v*np.cos(a),v*np.sin(a)
                if kind.get() in ("B","E + B"):
                    v=float(mag.get().replace(",","."))
                    if not np.isfinite(v) or not 0<v<=100:raise ValueError("B muss zwischen 0 und 100 mT liegen (größer als 0).")
                    b=v/1000*(-1 if direction.get().startswith("In ") else 1)
                result.append((float(ex),float(ey),float(b)));win.destroy()
            except ValueError as exc:messagebox.showerror("Ungültige Eingabe",str(exc),parent=win)
        ttk.Button(frm,text="Übernehmen" if existing else "Feld zeichnen",command=accept).grid(row=6,column=0,pady=8)
        ttk.Button(frm,text="Abbrechen",command=win.destroy).grid(row=6,column=1,pady=8)
        win.protocol("WM_DELETE_WINDOW",win.destroy)
        win.update_idletasks();win.wait_visibility();win.grab_set();win.focus_force()
        try:
            root.wait_window(win)
        finally:
            if own_root:root.destroy()
        return result[0] if result else None
    def new_field(_=None):
        # Open the dialog outside the Matplotlib Button release callback.
        # Keep a reference to the single-shot timer until the next request.
        if state.get("dialog_scheduled"):return
        state["dialog_scheduled"]=True
        state["pending"]=None;state["drag"]=None;state["preview"]=None
        timer=fig.canvas.new_timer(interval=30)
        timer.single_shot=True
        def open_dialog():
            try:configure_new_field()
            finally:state["dialog_scheduled"]=False
        timer.add_callback(open_dialog)
        state["dialog_timer"]=timer
        timer.start()
    def configure_new_field():
        state["running"]=False;play.label.set_text("Start")
        free=[i for i,r in enumerate(state["regions"]) if not r.active]
        if not free:
            note.set_text("Maximal drei Felder: zunächst ein Feld löschen.");fig.canvas.draw_idle();return
        try:values=field_dialog()
        except Exception as exc:
            note.set_text("Felddialog nicht verfügbar: "+str(exc));fig.canvas.draw_idle();return
        if values is None:draw();return
        idx=free[0]
        state["pending"]=(idx,values)
        state["drag"]=None;state["preview"]=None
        region_choice.set_active(idx);mouse.set_active(1)
        # Release stale widget mouse grabs after the modal dialog.
        if fig.canvas.mouse_grabber is not None:
            fig.canvas.release_mouse(fig.canvas.mouse_grabber)
        toolbar=getattr(fig.canvas,"toolbar",None)
        if toolbar is not None:
            mode=str(getattr(toolbar,"mode",""))
            if "pan" in mode.lower():toolbar.pan()
            elif "zoom" in mode.lower():toolbar.zoom()
        note.set_text("Neues Feld: Rechteck aufziehen ODER zwei gegenüberliegende Ecken anklicken.")
        mark()
        ax.set_title("ZEICHENMODUS – erste Ecke wählen",color="#8853ad")
        fig.canvas.draw_idle()
        try:
            widget=fig.canvas.get_tk_widget()
            widget.after_idle(widget.focus_set)
        except AttributeError:pass
    def edit_field(_=None):
        r=state["regions"][selected()]
        if not r.active:
            note.set_text("Zuerst ein vorhandenes Feld auswählen.");fig.canvas.draw_idle();return
        state["running"]=False;play.label.set_text("Start")
        try:values=field_dialog(r)
        except Exception as exc:
            note.set_text("Felddialog nicht verfügbar: "+str(exc));fig.canvas.draw_idle();return
        if values is not None:
            r.Ex,r.Ey,r.B=values;state["pending"]=None;load_region();mark()

    def load_region(_=None):
        if not state["regions"]:return
        previous=state["busy"]
        state["busy"]=True
        r=state["regions"][selected()]
        for s,v in zip(controls,[r.x*100,r.y*100,r.width*100,r.height*100,r.Ex,r.Ey,r.B*1000]):s.set_val(v)
        if enabled.get_status()[0]!=r.active:enabled.set_active(0)
        state["busy"]=previous;draw()
    def mark(_=None):
        if state["busy"]:return
        state.update(dirty=True,running=False)
        play.label.set_text("Start")
        draw()
    def update_region(_=None):
        if state["busy"]:return
        if not state["regions"][selected()].active and enabled.get_status()[0]:
            load_region();note.set_text("Zum Erstellen bitte Neues Feld verwenden.");fig.canvas.draw_idle();return
        x,y,w,h,ex,ey,b=[s.val for s in controls]
        state["regions"][selected()]=Region(x/100,y/100,w/100,h/100,ex,ey,b/1000,enabled.get_status()[0])
        mark()
    def parameters():
        x,y,v,a,t,q,m=[s.val for s in start]
        q,m=PARTICLES.get(particle.value_selected,(q*QE,m*ME))
        angle=np.deg2rad(a)
        return q,m,np.array([x,y])/100,v*1e5*np.array([np.cos(angle),np.sin(angle)]),t*1e-6
    def compute(_=None):
        q,m,p,v,t=parameters()
        if abs(q)<1e-35:
            # Neutral particle: straight motion permitted.
            q=0.
        note.set_text("Berechne Bahn ...");fig.canvas.draw_idle()
        state["data"]=simulate(q,m,p,v,state["regions"],t)
        state.update(dirty=False,fraction=0.,running=True)
        play.label.set_text("Pause")
        note.set_text("Bahn berechnet. Feldgrenzen idealisiert; E und B überlagern sich additiv.")
        draw()
    def preset_change(name):
        rr,kind,p,v,a=PRESETS[name]
        state["busy"]=True
        state["regions"]=[Region(**vars(r)) for r in rr]
        state["pending"]=None;state["drag"]=None;state["preview"]=None
        particle.set_active(list(PARTICLES).index(kind))
        for s,val in zip(start,[p[0]*100,p[1]*100,v/1e5,a,2,1,1836]):s.set_val(val)
        state["busy"]=False
        load_region()
        if name=="Freier Versuch":
            mouse.set_active(2);region_choice.set_active(0);mark()
            note.set_text("Leere Arbeitsfläche: Neues Feld anklicken, Feldart und Stärke wählen.")
        else:compute()
    def draw(_=None):
        if state["busy"] or not state["regions"]:return
        full,forces,symbols=checks.get_status()
        ax.clear()
        ax.set(xlim=(-24,24),ylim=(-24,24),aspect="equal",xlabel=r"$x$ / cm",ylabel=r"$y$ / cm")
        ax.grid(alpha=.15)
        if state["pending"] is not None:
            ax.set_title("ZEICHENMODUS · Feld "+str(state["pending"][0]+1)+" – "+("zweite Ecke wählen" if state["drag"] is not None else "erste Ecke wählen"),color="#8853ad",fontsize=11)
        for i,r in enumerate(state["regions"]):
            if not r.active:continue
            if state["drag"] is not None and state["drag"][2]=="move" and state["drag"][1]==i and state["preview"] is not None:
                xx,yy,ww,hh=state["preview"]
                r=Region(xx/100,yy/100,ww/100,hh/100,r.Ex,r.Ey,r.B,r.active)
            c="#ce8030" if r.B and np.hypot(r.Ex,r.Ey)>1e-9 else "#2475bd" if r.B else "#8853ad";x,y,w,h=np.array([r.x,r.y,r.width,r.height])*100
            ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor=c,alpha=.09,edgecolor="none"))
            ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fill=False,edgecolor=c,lw=2 if i==selected() else 1))
            kind="E + B" if r.B and np.hypot(r.Ex,r.Ey)>1e-9 else "B" if r.B else "E"
            ax.text(x-w/2+.5,y+h/2-.6,str(i+1)+" · "+kind,color=c,va="top",weight="bold",fontsize=9,clip_on=True)
            if symbols:
                for xx in np.linspace(x-w*.35,x+w*.35,4):
                    for yy in np.linspace(y-h*.35,y+h*.35,3):
                        if r.B:ax.text(xx,yy,"⊙" if r.B>0 else "⊗",color=c,alpha=.5,ha="center",va="center")
                        n=np.hypot(r.Ex,r.Ey)
                        if n:ax.annotate("",xy=(xx+r.Ex/n*1.1,yy+r.Ey/n*1.1),xytext=(xx-r.Ex/n*1.1,yy-r.Ey/n*1.1),arrowprops=dict(arrowstyle="->",color=c,lw=.8,alpha=.7))
        if state["preview"] is not None and state["drag"] is not None and state["drag"][2]=="new":
            x,y,w,h=state["preview"]
            ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fill=False,edgecolor=COLORS[selected()],lw=2,ls="--",zorder=8))
        q,m,p,v,t=parameters()
        ax.scatter(*(p*100),marker="+",color="#536478",s=65)
        graph.clear();graph.grid(alpha=.2)
        d=state["data"]
        if state["dirty"] or d is None:
            status.set_text("Parameter geändert – Berechnen / Start drücken")
            read.set_text("Feldbereiche können frei verschoben und überlagert werden.")
        else:
            k=int(state["fraction"]*(len(d["t"])-1))
            P=d["p"]*100
            if full:ax.plot(*P.T,color="#a4bdac",lw=.8,alpha=.6)
            ax.plot(*P[max(0,k-700):k+1].T,color=GREEN,lw=1.4)
            ax.scatter(*P[k],color=GREEN,s=32,zorder=6)
            vel=d["v"][k];Fe=d["Fe"][k];Fb=d["Fb"][k];Fr=Fe+Fb
            if forces:
                norm=max(np.linalg.norm(Fe),np.linalg.norm(Fb),np.linalg.norm(Fr),1e-35)
                for vec,col in [(Fe,"#8853ad"),(Fb,"#2475bd"),(Fr,RED)]:
                    if np.linalg.norm(vec)>0:ax.annotate("",xy=P[k]+vec/norm*3,xytext=P[k],arrowprops=dict(arrowstyle="->",color=col,lw=1.8))
            speed=np.linalg.norm(vel)
            if speed:ax.annotate("",xy=P[k]+vel/speed*2.5,xytext=P[k],arrowprops=dict(arrowstyle="->",color=GREEN,lw=1.6))
            if mode.value_selected=="Geschwindigkeit":
                val=np.linalg.norm(d["v"],axis=1);label=r"$v$ / (m/s)"
            elif mode.value_selected=="Beschleunigung":
                val=np.linalg.norm(d["a"],axis=1);label=r"$a$ / (m/s$^2$)"
            else:val=d["K"];label=r"$E_\mathrm{kin}$ / J"
            graph.plot(d["t"]*1e6,val,color=GREEN)
            graph.scatter(d["t"][k]*1e6,val[k],color=GREEN,s=26)
            graph.set(xlabel=r"$t$ / µs",ylabel=label)
            graph.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:sci(x,1)))
            ef,bf=fields(d["p"][k],state["regions"])
            read.set_text(r"$v$ = "+sci(speed)+" m/s   |   "+r"$E_\mathrm{kin}$ = "+sci(d["K"][k])+" J\n"+
                          r"$|F_\mathrm{el}|$ = "+sci(np.linalg.norm(Fe))+" N   |   "+r"$|F_\mathrm{L}|$ = "+sci(np.linalg.norm(Fb))+" N\n"+
                          r"$|F_\mathrm{res}|$ = "+sci(np.linalg.norm(Fr))+" N   |   "+r"$B_z$ = "+de(bf*1000)+" mT\n"+
                          r"$E_x$ = "+de(ef[0])+" V/m   |   "+r"$E_y$ = "+de(ef[1])+" V/m")
            status.set_text(d["status"] if state["fraction"]>=1 else "Teilchenbewegung")
        for A in [ax,graph]:
            for axis in (A.xaxis,A.yaxis):
                axis.set_major_locator(MaxNLocator(5))
                if not (A is graph and axis is graph.yaxis):
                    axis.set_major_formatter(FuncFormatter(lambda x,pos:de(x,2)))
        fig.canvas.draw_idle()
    def tick():
        if state["running"] and not state["dirty"]:
            state["fraction"]=min(1.,state["fraction"]+.006)
            if state["fraction"]>=1:state["running"]=False;play.label.set_text("Start")
            draw()
    def toggle(_):
        if state["dirty"]:compute();return
        if state["fraction"]>=1:state["fraction"]=0.
        state["running"]=not state["running"];play.label.set_text("Pause" if state["running"] else "Start")
    def again(_):
        if state["dirty"]:compute();return
        state.update(fraction=0.,running=True);play.label.set_text("Pause");draw()
    def point(event):
        if event.x is None or event.y is None:return None
        return np.clip(ax.transData.inverted().transform((event.x,event.y)),-24,24)
    def click(event):
        if event.button!=1 or event.x is None or event.y is None or not ax.bbox.contains(event.x,event.y):return
        p=point(event)
        if p is None:return
        if state["pending"] is not None:
            if state["drag"] is not None and state["drag"][2]=="new":
                if np.linalg.norm(p-state["drag"][0])>=1:
                    release(event,force=True)
                return
            state["drag"]=(p,state["pending"][0],"new",0,0,0,0)
            state["running"]=False
            note.set_text("Zweite Ecke wählen: ziehen oder erneut klicken.")
            fig.canvas.draw_idle()
            return
        if mouse.value_selected.startswith("Start") and event.key!="shift":
            x,y=np.clip(p,-23,23)
            state["busy"]=True;start[0].set_val(x);start[1].set_val(y);state["busy"]=False;mark()
            return
        if mouse.value_selected=="Feld verschieben" or event.key=="shift":
            candidates=[i for i,r in enumerate(state["regions"]) if r.active and abs(p[0]/100-r.x)<=r.width/2 and abs(p[1]/100-r.y)<=r.height/2]
            if not candidates:return
            idx=selected() if selected() in candidates else candidates[-1]
            region_choice.set_active(idx)
            r=state["regions"][idx]
            state["drag"]=(p,idx,"move",r.x*100,r.y*100,r.width*100,r.height*100)
            state["dirty"]=True
            state["running"]=False
            note.set_text("Feld "+str(idx+1)+" verschieben – Maustaste zum Übernehmen loslassen.")
            draw()
        else:
            if state["pending"] is None:
                note.set_text("Bitte zuerst Neues Feld anklicken und konfigurieren.");fig.canvas.draw_idle();return
            state["drag"]=(p,state["pending"][0],"new",0,0,0,0)
        state["running"]=False;play.label.set_text("Start")
    def geometry(event):
        p=point(event)
        if p is None or state["drag"] is None:return None
        origin,idx,kind,x,y,w,h=state["drag"]
        if kind=="new":
            lo=np.minimum(origin,p);hi=np.maximum(origin,p)
            w,h=np.maximum(hi-lo,2)
            x,y=np.clip((lo+hi)/2,-23,23)
        else:
            x,y=np.clip(np.array([x,y])+p-origin,-23,23)
        return float(x),float(y),float(w),float(h)
    def motion(event):
        if state["drag"] is None:return
        state["preview"]=geometry(event)
        if state["drag"][2]=="move" and state["preview"] is not None:
            previous=state["busy"];state["busy"]=True
            try:
                controls[0].set_val(state["preview"][0]);controls[1].set_val(state["preview"][1])
            finally:state["busy"]=previous
        draw()
    def release(event,force=False):
        if state["drag"] is None:return
        if event.button!=1:return
        if state["drag"][2]=="new" and not force and (event.x is None or event.y is None or not ax.bbox.contains(event.x,event.y)):return
        g=geometry(event);origin,idx,kind,*_=state["drag"]
        p=point(event)
        if kind=="new" and (p is None or np.linalg.norm(p-origin)<1):
            # A single click sets the first corner; keep it for the next click.
            return
        state["drag"]=None;state["preview"]=None
        if g is None:
            draw();return
        x,y,w,h=g
        r=state["regions"][idx]
        values=state["pending"][1] if kind=="new" and state["pending"] is not None else (r.Ex,r.Ey,r.B)
        state["regions"][idx]=Region(x/100,y/100,w/100,h/100,*values,True)
        if kind=="new":state["pending"]=None
        state["busy"]=True
        try:
            region_choice.set_active(idx)
            if kind=="new":mouse.set_active(2)
            load_region()
        finally:state["busy"]=False
        mark()
        note.set_text("Feld "+str(idx+1)+" erstellt/bearbeitet. "+str(sum(not r.active for r in state["regions"]))+" freie Feldplätze. Neues Feld oder Berechnen / Start wählen.")
        fig.canvas.draw_idle()
    def delete_region(_):
        state["pending"]=None;state["drag"]=None;state["preview"]=None
        state["regions"][selected()].active=False
        load_region();mark()
        note.set_text("Feld gelöscht; freier Platz für ein neues Feld.")
        fig.canvas.draw_idle()
    def file_dialog(write):
        from tkinter import Tk,filedialog
        root=Tk();root.withdraw()
        try:
            if write:return filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("Versuch","*.json")])
            return filedialog.askopenfilename(filetypes=[("Versuch","*.json")])
        finally:root.destroy()
    def save_file(_):
        try:
            name=file_dialog(True)
            if name:
                with open(name,"w",encoding="utf-8") as f:json.dump(dict(regions=[vars(r) for r in state["regions"]],particle=particle.value_selected,start=[s.val for s in start]),f,indent=2)
                note.set_text("Versuch gespeichert.")
        except Exception as exc:note.set_text("Speichern fehlgeschlagen: "+str(exc))
        fig.canvas.draw_idle()
    def load_file(_):
        try:
            name=file_dialog(False)
            if not name:return
            with open(name,encoding="utf-8") as f:data=json.load(f)
            rr=[Region(**r) for r in data["regions"]]
            values=data["start"]
            if len(rr)!=3 or len(values)!=7 or data["particle"] not in list(PARTICLES)+["Benutzerdefiniert"]:raise ValueError("Ungültige Versuchsdatei")
            for r in rr:
                vals=[r.x*100,r.y*100,r.width*100,r.height*100,r.Ex,r.Ey,r.B*1000]
                if not all(np.isfinite(v) and spec[1]<=v<=spec[2] for v,spec in zip(vals,region_specs)):raise ValueError("Feldparameter außerhalb des Bereichs")
            if not all(np.isfinite(v) and spec[1]<=v<=spec[2] for v,spec in zip(values,start_specs)):raise ValueError("Startparameter außerhalb des Bereichs")
            state["busy"]=True;state["regions"]=rr;state["pending"]=None
            particle.set_active((list(PARTICLES)+["Benutzerdefiniert"]).index(data["particle"]))
            for s,v in zip(start,values):s.set_val(v)
            state["busy"]=False;load_region();compute()
        except Exception as exc:
            state["busy"]=False;note.set_text("Laden fehlgeschlagen: "+str(exc));fig.canvas.draw_idle()
    def cancel_drawing(event):
        if event.key=="escape":
            state["pending"]=None;state["drag"]=None;state["preview"]=None
            mouse.set_active(2);load_region();note.set_text("Zeichnen/Verschieben abgebrochen.");draw()
    fig.canvas.mpl_connect("key_press_event",cancel_drawing)
    preset.on_clicked(preset_change);particle.on_clicked(mark);region_choice.on_clicked(load_region)
    enabled.on_clicked(update_region)
    for s in controls:s.on_changed(update_region)
    for s in start:s.on_changed(mark)
    checks.on_clicked(draw);mode.on_clicked(draw)
    calc.on_clicked(compute);play.on_clicked(toggle);restart.on_clicked(again)
    save.on_clicked(save_file);load.on_clicked(load_file)
    new.on_clicked(new_field);edit.on_clicked(edit_field)
    delete.on_clicked(delete_region)
    fig.canvas.mpl_connect("button_press_event",click)
    fig.canvas.mpl_connect("motion_notify_event",motion)
    fig.canvas.mpl_connect("button_release_event",release)
    timer=fig.canvas.new_timer(interval=70);timer.add_callback(tick);timer.start()
    preset_change("Wien-Filter");plt.show()
if __name__=="__main__":
    if "--test" in sys.argv:tests()
    else:main()
