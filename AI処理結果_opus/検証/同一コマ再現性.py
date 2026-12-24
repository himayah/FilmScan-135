# 独立検証: 同じコマを別光源・裏表逆・別アングルで撮った19組。出力どうしの幾何のずれ(mm)と、向き推定の試験
import numpy as np,cv2,json,os
from multiprocessing import Pool
O=str(__import__('pathlib').Path(__file__).resolve().parents[1]).replace(chr(92),'/')+'/positive/'
rd=lambda n:cv2.imdecode(np.fromfile(O+f'IMG_{n}.jpg',np.uint8),0)
A=[f'{i:04d}' for i in list(range(452,473)) if i not in(453,464)]; B=[f'{i:04d}' for i in range(473,492)]
def one(p):
    a,b=[rd(x) for x in p]; port=a.shape[0]>a.shape[1]; sz=(990,1488) if port else (1488,990); a,b=[cv2.createCLAHE(3,(8,8)).apply(cv2.resize(x,sz,interpolation=cv2.INTER_AREA)) for x in(a,b)]
    s=cv2.SIFT_create(4000); ka,da=s.detectAndCompute(a,None); kb,db=s.detectAndCompute(b,None); m=[x for x,y in cv2.BFMatcher().knnMatch(da,db,k=2) if x.distance<.75*y.distance]
    pa=np.float32([ka[x.queryIdx].pt for x in m]); pb=np.float32([kb[x.trainIdx].pt for x in m]); H,k=cv2.findHomography(pa,pb,cv2.RANSAC,8); k=k.ravel()>0; d=(pb-pa)[k]/40
    e=np.hypot(*d.T); sm=(cv2.perspectiveTransform(pa[None],H)[0]-pb)[k]/40
    return p,k.sum(),np.median(e),np.percentile(e,95),np.median(d,0),np.median(np.hypot(*(d-np.median(d,0)).T))
if __name__=='__main__':
    with Pool(8) as q: R=q.map(one,list(zip(A,B)))
    for r in R: print(*r[0],r[1],'med %.3f p95 %.3f mm'%r[2:4],'shift',r[4].round(3),'平行移動除去後 %.3f'%r[5])
    print('全体 median of med %.3f max med %.3f / max p95 %.3f'%(np.median([r[2] for r in R]),max(r[2] for r in R),max(r[3] for r in R)))
    import csv; man={r['コマ']:int(r['回転']) for r in csv.DictReader(open(O+'../計測結果.csv',encoding='utf-8-sig')) if r['回転']!='0'}; ok=t=0; bad=[]
    conf={r['コマ']:r['確信度'] for r in csv.DictReader(open(O+'../計測結果.csv',encoding='utf-8-sig'))}
    for f in sorted(os.listdir(O)):
        n=f[:-4]
        if conf[n] in('REVIEW','MANUAL'): continue
        g=np.rot90(rd(n[4:]),-man.get(n,0)).astype(float); h,w=g.shape; v=[g[:h//4].mean(),g[:,-w//4:].mean(),g[-h//4:].mean(),g[:,:w//4].mean()]; k=int(np.argmax(v)); t+=1   # 明るい辺を上: 上0 右1 下2 左3
        if k==man.get(n,0): ok+=1
        else: bad.append((n[4:],man.get(n,0),k))
    print('「最も明るい辺が上」規則',ok,'/',t,bad); print('回転なしのまま正しい',sum(1 for n in conf if conf[n] not in('REVIEW','MANUAL') and n not in man),'/',t)
