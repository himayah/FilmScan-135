# 反り補正の1点抜き検証 + 単独処理時間
import importlib.util,sys,time,numpy as np,cv2
from multiprocessing import Pool
from pathlib import Path
R=str(__import__('pathlib').Path(__file__).resolve().parents[2]).replace(chr(92),'/')+'/'
sp=importlib.util.spec_from_file_location('refimpl',R+'AI処理結果_opus/参照実装.py'); m=importlib.util.module_from_spec(sp); sys.modules['refimpl']=m; sp.loader.exec_module(m)
P,D=m.P,m.D
def fit(mm,px,poly):
    H,_=cv2.findHomography(mm,px,0); N=m.FilmMap(H); N.ur=(mm[:,0].min(),mm[:,0].max()); N.full=len(mm)>=16
    if poly:
        r=px-N(mm); B=N.basis(mm,N.full); w=np.ones(len(mm))
        for _ in range(8):
            c=np.linalg.solve(B.T@(B*w[:,None])+1e-3*np.eye(B.shape[1]),B.T@(r*w[:,None])); e=np.hypot(*(r-B@c).T); sg=1.48*np.median(e)+.3; w=1/(1+(e/(2*sg))**2)
        N.c=c
    return N
def one(p):
    rgb=m.load_rgb(p); g=m.gray_of(rgb); M,i=m.fit_lattice(rgb); mm=[];q=[]
    for k in range(-9,10):
        for r in (0,1):
            z=m.measure_hole(g,M,k*P,r*D) or m.measure_clipped(g,M,k*P,r)
            if z: mm.append((k*P,r*D)); q.append(M([z])[0])
    mm=np.array(mm);q=np.array(q);o=[]
    for j in range(len(mm)):
        if mm[j,0] in (mm[:,0].min(),mm[:,0].max()): continue      # 端は外挿になるので除く
        k=np.arange(len(mm))!=j; o.append([np.hypot(*(fit(mm[k],q[k],b)(mm[j:j+1])[0]-q[j]))/i['px_per_mm'] for b in (0,1)])
    return np.array(o)
if __name__=='__main__':
    F=sorted(Path(R+'Samples').rglob('*.HEIC'))
    with Pool(12) as po: O=po.map(one,F,1)
    a=np.concatenate(O); print('1点抜き誤差mm 射影のみ 中央値%.3f 95%%%.3f 最大%.3f / 反り込み 中央値%.3f 95%%%.3f 最大%.3f n=%d'%(*[f(a[:,0]) for f in(np.median,lambda x:np.percentile(x,95),max)],*[f(a[:,1]) for f in(np.median,lambda x:np.percentile(x,95),max)],len(a)))
    z=np.array([np.median(x,0) for x in O]); print('反り込みの方が良い画像',(z[:,1]<z[:,0]).sum(),'/',len(z))
    import tempfile; TMP=tempfile.mkdtemp(); T=[]
    for p in F[::19][:4]:
        r=m.pass1(p); ro=dict(m.NOMINAL); x=m.pass2((r,ro,Path(TMP),False,0,None,True,False)); T.append((r['t_load'],r['t_ana']+x['t_dec'],x['t_ren'])); print(p.stem,'読込%.2f 解析%.2f 描画(再読込込み)%.2f'%T[-1])
    import shutil; shutil.rmtree(TMP)
