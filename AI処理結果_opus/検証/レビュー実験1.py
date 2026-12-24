# 設計書1.3のレビュー当時の記録。今の参照実装では正しく動かないので止める。後継は 設計変更の確認.py
raise SystemExit('レビュー当時の参照実装用です。設計変更の確認.py を使ってください')
# レビュー用の実験: 設計の主張を崩せるか試す(プロジェクトには書き込まない)
import importlib.util,sys,json,csv,numpy as np,cv2; sys.dont_write_bytecode=True
from pathlib import Path; from multiprocessing import Pool
R=Path(__file__).resolve().parents[2]; sp=importlib.util.spec_from_file_location('refimpl',R/'AI処理結果_opus/参照実装.py'); m=importlib.util.module_from_spec(sp); sys.modules['refimpl']=m; sp.loader.exec_module(m)
C={r['コマ']:r for r in csv.DictReader(open(R/'AI処理結果_opus/計測結果.csv',encoding='utf-8-sig'))}
RO={'Samples':dict(W=36.4,T=1.658,B=26.308,phi=2.238),'fs001':dict(W=37.475,T=1.525,B=26.425,phi=2.513),'fs002':dict(W=37.3,T=1.538,B=26.45,phi=2.256),'fs003':dict(W=37.438,T=1.521,B=26.383,phi=2.106)}
load0=m.load_rgb
def L(r): return r['L'].astype(np.float32)
def phase(p):     # ロールの位相が違っていたら(混在・送りむら) 各コマはどう判定されるか
    r=m.pass1(p); ro=RO[p.parent.name]; c=C[p.stem]; o=[]
    for d in (0,.6,1.2,2.3):
        q=dict(ro,phi=(ro['phi']+d)%m.P); x=m.decide(L(r),r['u0'],r['u1'],r['c0'],q); e=x['edges']; o.append((d,x['conf'],abs(e['L']['pos']+e['L']['bow']-float(c['L_mm'])),e['L']['s'],e['R']['s'],e['R']['pos']+e['R']['bow']-e['L']['pos']-e['L']['bow']-ro['W']))
    return p.stem,c['確信度'],o
def variant(a):   # 回転・縮尺を変えた入力。四隅を元画像の座標へ戻して比べる
    p,kind=a; ro=RO[p.parent.name]; im=load0(p); h,w=im.shape[:2]
    if kind[0]=='r': k=int(kind[1:])//90; v=np.ascontiguousarray(np.rot90(im,k))
    else: s=float(kind[1:]); v=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC)
    def corners(img):
        m.load_rgb=lambda _:img
        r=m.pass1(p)
        if 'error' in r: return r['error']
        best=None
        for ph in ({ro['phi']} | ({m.P-ro['phi']} if kind in('r180','r270','r90') else set())):   # 180度で位相の符号が反転する
            x=m.decide(L(r),r['u0'],r['u1'],r['c0'],dict(ro,phi=ph) if ph==ro['phi'] else dict(ro,phi=ph,T=m.D-ro['B'],B=m.D-ro['T']))
            if best is None or x['coarse']['score']>best['coarse']['score']: best=x
        e=best['edges']; return best['conf'],r['M']([[e['L']['pos'],e['T']['pos']],[e['R']['pos'],e['T']['pos']],[e['R']['pos'],e['B']['pos']],[e['L']['pos'],e['B']['pos']]]),r['info']['px_per_mm']
    a0=corners(im); b=corners(v)
    if isinstance(b,str): return p.stem,kind,b,None
    q=b[1].copy()
    if kind[0]=='s': q=(q+.5)/s-.5
    else:
        x,y=q[:,0],q[:,1]; q=np.stack({1:(w-1-y,x),2:(w-1-x,h-1-y),3:(y,h-1-x)}[k],1)
    d=np.sort([min(np.hypot(*(a0[1]-z).T)) for z in q])/a0[2]; return p.stem,kind,f'{a0[0]}→{b[0]}',float(d.max())
if __name__=='__main__':
    F=[p for p in sorted((R/'Samples').rglob('*.HEIC')) if C[p.stem]['確信度']=='HIGH']; sub=F[::6]
    with Pool(10) as po:
        a=po.map_async(phase,F[::2],1); b=po.map_async(variant,[(p,k) for p in sub[:8] for k in('r90','r180','r270','s0.5','s0.35','s1.42','s2')],1); A,B=a.get(),b.get()
    print('--- ロール位相をずらしたとき(元HIGHのコマ)')
    for i in range(4):
        x=[o[i] for _,_,o in A]; bad=[z for z in x if z[2]>.3]; import collections
        print('ずれ%.1fmm'%x[0][0],dict(collections.Counter(z[1] for z in x)),'枠0.3mm超の誤り',len(bad),dict(collections.Counter(z[1] for z in bad)),'誤りの最大%.2f'%max(z[2] for z in x))
    print('--- 入力の変形'); 
    for k in('r90','r180','r270','s0.5','s0.35','s1.42','s2'):
        x=[z for z in B if z[1]==k]; print(k,'失敗',[(z[0][4:],z[2]) for z in x if z[3] is None],'ずれmm',[round(z[3],2) for z in x if z[3] is not None],[z[2] for z in x if z[3] is not None and z[3]>.3])
