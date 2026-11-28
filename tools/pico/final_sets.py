"""Final clip sets from segment_takes.py output: in-place turns filtered (>= 90 deg, >= 2 alternating steps, <= 0.35 m drift,
<= 1.2 m path) and straight crossings cut from the stepping takes (run >= 1 m at > 0.25 m/s within 50 deg of heading, >= 3 steps).
    SEG_OUT=<segments dir> STONES_SRC=<stones_clips.pkl> python final_sets.py
Writes SEG_OUT/final_turn_in_place.pkl, final_stepping_cross.pkl and review_walks.npz."""
import joblib, numpy as np, mujoco, json, os
OUT=os.path.expanduser(os.environ.get("SEG_OUT","~/pico_stone_takes/20261128_segments"))
RD=os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
spec=mujoco.MjSpec.from_file(RD+"/mjcf/x2_ultra.xml"); spec.meshdir=RD+"/urdf/x2_ultra/meshes"; m=spec.compile(); d=mujoco.MjData(m)
JN=[m.joint(j).name for j in range(1,m.njnt)]
fl,fr=m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
def feet_of(c):
    P,Q,D=c["root_trans_offset"],c["root_rot"],c["dof"]; F=np.zeros((len(P),2,3)); QP=np.zeros((len(P),7+len(JN)))
    for t in range(len(P)):
        d.qpos[:3]=P[t]; d.qpos[3:7]=[Q[t,3],*Q[t,:3]]; d.qpos[7:]=D[t]; mujoco.mj_kinematics(m,d); F[t,0],F[t,1]=d.xpos[fl],d.xpos[fr]; QP[t]=d.qpos
    return F,QP
def lifts(F):
    up=(F[...,2]-F[...,2].min(0))>0.03; L=sorted((t,f) for f in (0,1) for t in range(1,len(F)) if up[t,f] and not up[t-1,f]); s=[f for _,f in L]
    return len(L), sum(1 for a,b in zip(s,s[1:]) if a!=b)
def yaw(Q):
    x,y,z,w=Q[:,0],Q[:,1],Q[:,2],Q[:,3]; return np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
# turns: from the segmenter, filtered
T0=joblib.load(OUT+"/turn_in_place.pkl"); turns={}
for n,c in T0.items():
    F,_=feet_of(c); L,A=lifts(F); ps=yaw(c["root_rot"]); P=c["root_trans_offset"]
    deg=np.degrees(ps.max()-ps.min()); tr=np.linalg.norm(P[-1,:2]-P[0,:2]); path=np.linalg.norm(np.diff(P[:,:2],axis=0),axis=1).sum()
    if deg>=90 and A>=2 and tr<=0.35 and path<=1.2:
        c=dict(c, turn_deg=float(deg), travel_m=float(tr), steps=L, alternating=A, step_height_m=float((F[...,2]-F[...,2].min(0)).max())); turns[n]=c
# crossings: straight moving runs in the stepping-stone takes
S=joblib.load(os.path.expanduser(os.environ.get("STONES_SRC","~/pico_stone_takes/20261128_stones/stones_clips.pkl"))); cross={}
for n,c in S.items():
    P=c["root_trans_offset"]; T=len(P); v=np.gradient(P[:,:2],axis=0)*50; sp=np.linalg.norm(v,axis=1); hd=np.unwrap(np.arctan2(v[:,1],v[:,0]))
    t=0
    while t<T:
        if sp[t]>0.25:
            s=t
            while t<T and sp[t]>0.25 and abs(hd[t]-hd[s])<np.radians(50): t+=1
            if np.linalg.norm(P[t-1,:2]-P[s,:2])>=1.0:
                a,b=max(0,s-25),min(T,t+25); sub=dict(root_trans_offset=P[a:b],root_rot=c["root_rot"][a:b],dof=c["dof"][a:b],fps=50,src=n,t0_s=a/50)
                F,_=feet_of(sub); L,A=lifts(F)
                if L>=3:
                    sub.update(length_m=float(np.linalg.norm(P[t-1,:2]-P[s,:2])), steps=L, alternating=A, step_height_m=float((F[...,2]-F[...,2].min(0)).max()))
                    cross["cross_%s_t%04.1f" % (n.replace("pico_from_",""),a/50)]=sub
        t+=1
joblib.dump(turns,OUT+"/final_turn_in_place.pkl"); joblib.dump(cross,OUT+"/final_stepping_cross.pkl")
print("in-place turns kept:",len(turns),"of",len(T0),"| crossings:",len(cross))
for n,c in cross.items(): print("  %-28s %4.1f s  %.2f m  %2d steps  step height %2.0f cm" % (n, len(c["root_trans_offset"])/50, c["length_m"], c["steps"], 100*c["step_height_m"]))
# review walks: 6 turns (largest), 6 crossings (longest)
W=[]
for k,(n,c) in enumerate(sorted(turns.items(), key=lambda x:-x[1]["turn_deg"])[:6]):
    _,QP=feet_of(c); W.append(dict(family="IN-PLACE TURN %.0f deg, %d steps, drift %.2f m" % (c["turn_deg"],c["steps"],c["travel_m"]), level=k, kind=n, step=0, qpos=QP[::max(1,len(QP)//250)].astype(np.float32), why=[]))
for k,(n,c) in enumerate(sorted(cross.items(), key=lambda x:-x[1]["length_m"])[:6]):
    _,QP=feet_of(c); W.append(dict(family="STEPPING CROSSING %.1f m, %d steps" % (c["length_m"],c["steps"]), level=6+k, kind=n, step=0, qpos=QP[::max(1,len(QP)//250)].astype(np.float32), why=[]))
np.savez_compressed(OUT+"/review_walks.npz", walks=np.array(W,dtype=object), joint_names=np.array(JN))
