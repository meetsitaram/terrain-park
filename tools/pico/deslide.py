import os
"""Remove stance-foot sliding (user, 2026-11-28: "see if you can reduce foot slide - probably low quality pico recordings"): per frame,
the horizontal motion of the foot(s) on the ground (sole within 3 cm of its lowest, foot speed under 0.5 m/s) is subtracted from the
root, so a planted foot stays put; joints are unchanged. Reports stance-foot slide before / after (m per second of stance)."""
import joblib, numpy as np, mujoco, sys
src, out = sys.argv[1], sys.argv[2]
RD=os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
s=mujoco.MjSpec.from_file(RD+"/mjcf/x2_ultra.xml"); s.meshdir=RD+"/urdf/x2_ultra/meshes"; m=s.compile(); d=mujoco.MjData(m)
fl,fr=m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
def feet(P,Q,D):
    F=np.zeros((len(P),2,3))
    for t in range(len(P)):
        d.qpos[:3]=P[t]; d.qpos[3:7]=[Q[t,3],*Q[t,:3]]; d.qpos[7:]=D[t]; mujoco.mj_kinematics(m,d); F[t,0],F[t,1]=d.xpos[fl],d.xpos[fr]
    return F
def stance(F):
    z=F[...,2]-F[...,2].min(0); v=np.linalg.norm(np.gradient(F[...,:2],axis=0),axis=-1)*50
    return (z<0.03)&(v<0.5)
def slide(F,st):
    dv=np.linalg.norm(np.diff(F[...,:2],axis=0),axis=-1); s_=st[1:]&st[:-1]
    return (dv*s_).sum()/max(s_.sum()/50,1e-6)
C=joblib.load(src); O={}; b=[]; a=[]
for n,c in C.items():
    P,Q,D=c["root_trans_offset"].copy(),c["root_rot"],c["dof"]
    F=feet(P,Q,D); st=stance(F); b.append(slide(F,st))
    off=np.zeros(2); P2=P.copy()
    for t in range(1,len(P)):
        both=st[t]&st[t-1]
        if both.any():
            off-= (F[t,both,:2]-F[t-1,both,:2]).mean(0)
        P2[t,:2]=P[t,:2]+off
    F2=feet(P2,Q,D); a.append(slide(F2,stance(F2)))
    O[n]=dict(c, root_trans_offset=P2.astype(np.float32), deslid=True)
joblib.dump(O,out)
print("%d clips: stance-foot slide median %.3f -> %.3f m/s, 90th pct %.3f -> %.3f m/s" % (len(O), np.median(b), np.median(a), np.percentile(b,90), np.percentile(a,90)))
