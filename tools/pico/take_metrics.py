"""clips.pkl -> per-take metrics (turn, travel, lift-offs, alternations, step height) + walks.npz for replay_fault_walks.py"""
import joblib, numpy as np, mujoco, os, sys, json
clips_f, out_dir = sys.argv[1], sys.argv[2]
RD=os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
spec=mujoco.MjSpec.from_file(RD+"/mjcf/x2_ultra.xml"); spec.meshdir=RD+"/urdf/x2_ultra/meshes"; m=spec.compile(); d=mujoco.MjData(m)
JN=[m.joint(j).name for j in range(1,m.njnt)]
fl,fr=m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
C=joblib.load(clips_f); walks=[]; rows={}
for n,c in sorted(C.items()):
    P,Q,D=c["root_trans_offset"],c["root_rot"],c["dof"]; T=len(P)
    feet=np.zeros((T,2,3)); qp=np.zeros((T,7+len(JN)))
    for t in range(T):
        d.qpos[:3]=P[t]; d.qpos[3:7]=[Q[t,3],Q[t,0],Q[t,1],Q[t,2]]; d.qpos[7:]=D[t]; mujoco.mj_kinematics(m,d)
        feet[t,0],feet[t,1]=d.xpos[fl],d.xpos[fr]; qp[t]=d.qpos
    x,y,z,w=Q[:,0],Q[:,1],Q[:,2],Q[:,3]; yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    fz=feet[...,2]-feet[...,2].min(0); up=fz>0.03
    lifts=sorted((t,f) for f in (0,1) for t in range(1,T) if up[t,f] and not up[t-1,f]); seq=[f for _,f in lifts]
    alt=sum(1 for a,b in zip(seq,seq[1:]) if a!=b)
    trav=float(np.linalg.norm(P[-1,:2]-P[0,:2])); path=float(np.linalg.norm(np.diff(P[:,:2],axis=0),axis=1).sum()); turn=float(np.degrees(yaw.max()-yaw.min()))
    rows[n]=dict(seconds=T/50, turn_deg=turn, travel_m=trav, path_m=path, lift_offs=len(lifts), alternating=alt, max_step_height_m=float(fz.max()))
    step=max(1,T//250)
    walks.append(dict(family="turn %.0f deg, %d steps, step height %.0f cm" % (turn,len(lifts),100*fz.max()), level=len(walks), kind=n[5:], step=0, qpos=qp[::step].astype(np.float32), why=["travel %.2f m" % trav]))
os.makedirs(out_dir, exist_ok=True)
np.savez_compressed(out_dir+"/walks.npz", walks=np.array(walks,dtype=object), joint_names=np.array(JN))
json.dump(rows, open(out_dir+"/metrics.json","w"), indent=1)
for n,r in rows.items(): print("%-24s %5.1f s turn %4.0f deg travel %.2f path %.2f lifts %2d alt %2d step %2.0f cm" % (n[10:], r["seconds"], r["turn_deg"], r["travel_m"], r["path_m"], r["lift_offs"], r["alternating"], 100*r["max_step_height_m"]))
