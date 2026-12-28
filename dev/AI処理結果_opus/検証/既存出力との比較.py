# 既存(Sonnet)出力の四隅を、新しい出力との対応点で mm 座標に直す
import numpy as np,cv2,csv,glob,os,json
from multiprocessing import Pool
R=str(__import__('pathlib').Path(__file__).resolve().parents[2]).replace(chr(92),'/')+'/'; rd=lambda f:cv2.imdecode(np.fromfile(f,np.uint8),0)
C={r['コマ']:r for r in csv.DictReader(open(R+'AI処理結果_opus/計測結果.csv',encoding='utf-8-sig'))}; Q={n:int(r['回転']) for n,r in C.items()}
def one(f):
    n=os.path.basename(f)[:8]; a=rd(f); b=np.ascontiguousarray(np.rot90(rd(R+f'AI処理結果_opus/positive/{n}.jpg'),-Q.get(n,0))); c=C[n]; ka=1200/max(a.shape); kb=1200/max(b.shape); cl=cv2.createCLAHE(3,(8,8))
    a2,b2=[cl.apply(cv2.resize(x,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)) for x,k in((a,ka),(b,kb))]; s=cv2.SIFT_create(4000); best=None
    for fl in(0,1):
        x=a2[:,::-1].copy() if fl else a2; k1,d1=s.detectAndCompute(x,None); k2,d2=s.detectAndCompute(b2,None); g=[u for u,v in cv2.BFMatcher().knnMatch(d1,d2,k=2) if u.distance<.75*v.distance]
        if len(g)<8: continue
        H,k=cv2.findHomography(np.float32([k1[u.queryIdx].pt for u in g]),np.float32([k2[u.trainIdx].pt for u in g]),cv2.RANSAC,4)
        if H is not None and(best is None or k.sum()>best[0]): best=(int(k.sum()),fl,H)
    if best is None: return n,None
    h,w=a2.shape; q=cv2.perspectiveTransform(np.float32([[[0,0],[w,0],[w,h],[0,h]]]),best[2])[0]; L,Rr,T,B=[float(c[k+'_mm']) for k in'LRTB']
    q=np.stack([q[:,0]/b2.shape[1]*(Rr-L-.2)+.1,q[:,1]/b2.shape[0]*(B-T-.2)+.1],1); W,Hh=Rr-L,B-T
    return n,best[0],best[1],a.shape,q,W,Hh
if __name__=='__main__':
    F=sorted(glob.glob(R+'../main/AI処理結果/IMG_*_positive.jpg')); E=[]
    with Pool(10) as p:
        for r in p.map(one,F):
            if r[1] is None: print(r[0],'対応点不足'); continue
            n,k,fl,sh,q,W,H=r; o=q[np.argsort(q[:,0])]; l,rr=o[:2,0],o[2:,0]; o=q[np.argsort(q[:,1])]; t,b=o[:2,1],o[2:,1]
            e=np.r_[-l,rr-W,-t,b-H]; E.append(e); print(n,'一致',k,'鏡像',fl,'はみ出しmm(+余分/-欠け) 左%.2f %.2f 右%.2f %.2f 上%.2f %.2f 下%.2f %.2f'%tuple(e))
    E=np.array(E); print('枚数',len(E),'|ずれ|中央値 長手%.2f 幅%.2f 最大%.2f'%(np.median(abs(E[:,:4])),np.median(abs(E[:,4:])),abs(E).max()))
