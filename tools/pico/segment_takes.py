"""Cut Pico X2 takes into in-place turn clips and stepping (crossing) clips.
turn:  >= 90 deg of yaw within the segment, end-to-end travel <= 0.35 m, >= 2 lift-offs
cross: >= 1.5 m travel along a nearly straight line (heading change <= 45 deg), >= 4 lift-offs
Segments are cut at double-support moments (both feet down), 1 s of standing kept where available."""
import joblib, numpy as np, mujoco, sys, json, os
srcs, out = sys.argv[1:-1], sys.argv[-1]
RD=os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
spec=mujoco.MjSpec.from_file(RD+"/mjcf/x2_ultra.xml"); spec.meshdir=RD+"/urdf/x2_ultra/meshes"; m=spec.compile(); d=mujoco.MjData(m)
fl,fr=m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
SKIP = set(x for x in os.environ.get("SKIP_TAKES", "").split(",") if x)   # take names to leave out (bad takes)
turns, cross, rep = {}, {}, []
for f in srcs:
    for n,c in joblib.load(f).items():
        if n in SKIP: continue
        P,Q,D=c["root_trans_offset"],c["root_rot"],c["dof"]; T=len(P)
        feet=np.zeros((T,2,3))
        for t in range(T):
            d.qpos[:3]=P[t]; d.qpos[3:7]=[Q[t,3],*Q[t,:3]]; d.qpos[7:]=D[t]; mujoco.mj_kinematics(m,d); feet[t,0],feet[t,1]=d.xpos[fl],d.xpos[fr]
        x,y,z,w=Q[:,0],Q[:,1],Q[:,2],Q[:,3]; yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        up=(feet[...,2]-feet[...,2].min(0))>0.03; ds=~up.any(1)
        # cut points: middles of double-support runs
        cuts=[]; t=0
        while t<T:
            if ds[t]:
                s=t
                while t<T and ds[t]: t+=1
                cuts.append((s+t)//2)
            else: t+=1
        cuts=sorted(set([0]+cuts+[T-1]))
        lifts=lambda a,b: sum(1 for f_ in (0,1) for t_ in range(a+1,b) if up[t_,f_] and not up[t_-1,f_])
        # greedy: longest valid segment from each cut
        i=0
        while i<len(cuts)-1:
            best=None
            for j in range(len(cuts)-1, i, -1):
                a,b=cuts[i],cuts[j]
                if b-a<50: break
                tr=np.linalg.norm(P[b,:2]-P[a,:2]); turn=abs(yaw[b]-yaw[a]); span=yaw[a:b].max()-yaw[a:b].min(); L=lifts(a,b)
                hd=np.arctan2(*(P[b,1::-1]-P[a,1::-1])) if tr>0.1 else 0
                path=np.linalg.norm(np.diff(P[a:b,:2],axis=0),axis=1).sum()
                if tr<=0.35 and path<=1.0 and span>=np.radians(90) and L>=2:
                    best=("turn",a,b,np.degrees(span),tr,L); break
                if tr>=1.0 and path<=1.4*tr and span<=np.radians(60) and L>=3 and b-a<=20*50:
                    best=("cross",a,b,np.degrees(span),tr,L); break
            if best:
                k,a,b,deg,tr,L=best; a2,b2=max(0,a-25),min(T,b+25)
                clip=dict(root_trans_offset=P[a2:b2],root_rot=Q[a2:b2],dof=D[a2:b2],fps=50,src=n,t0_s=a2/50)
                (turns if k=="turn" else cross)["%s_%s_t%04.1f" % (k,n.replace("pico_from_",""),a2/50)]=clip
                rep.append((k,n,a2/50,(b2-a2)/50,deg,tr,L)); i=cuts.index(b)
            else: i+=1
os.makedirs(out,exist_ok=True); joblib.dump(turns,out+"/turn_in_place.pkl"); joblib.dump(cross,out+"/stepping_cross.pkl")
json.dump([[str(v) if isinstance(v,str) else float(v) for v in r] for r in rep],open(out+"/segments.json","w"),indent=0)
print("in-place turn clips:",len(turns),"| crossing clips:",len(cross))
for r in rep: print("  %-5s %-18s at %5.1f s, %4.1f s, %4.0f deg, travel %.2f m, %2d lift-offs" % r)
