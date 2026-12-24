# 設計書1.3のレビュー当時の記録。今の参照実装では正しく動かないので止める。後継は 設計変更の確認.py
raise SystemExit('レビュー当時の参照実装用です。設計変更の確認.py を使ってください')
import sys; sys.argv=[sys.argv[0]]
from レビュー実験1 import *
from multiprocessing.pool import ThreadPool; import time,collections
def lin(p):     # 「輝度」を線形輝度と読み違えて実装した場合
    g0=m.gray_of; r0=m.pass1(p)
    m.gray_of=lambda x:g0(x)
    R0=m.resample
    m.resample=lambda img,M,*a:R0((np.clip(m.linear_gray(load0(p)),0,1)*255).astype(np.uint8) if img.ndim==2 and a[-1]==m.S and a[2]==-4.5 else img,M,*a)
    try: r=m.pass1(p)
    finally: m.resample=R0
    ro=RO[p.parent.name]; x=m.decide(L(r),r['u0'],r['u1'],r['c0'],ro); e=x['edges']; c=C[p.stem]
    return p.stem,c['確信度'],x['conf'],max(abs(e[k]['pos']+e[k]['bow']-float(c[k+'_mm'])) for k in'LR')
if __name__=='__main__':
    A=sorted((R/'Samples').rglob('*.HEIC')); F=[p for p in A if C[p.stem]['確信度']=='HIGH']
    with Pool(10) as po:
        x=po.map(lin,A[::2],1); print('線形輝度で実装:',collections.Counter((a,b) for _,a,b,_ in x),'HIGH/ESTで0.3mm超',[(n,b,round(d,1)) for n,_,b,d in x if d>.3 and b!='REVIEW'])
        z=po.map(phase,F[::2],1); print('位相1.2/2.3でESTIMATEDのまま誤り',[(n,o[i]) for n,_,o in z for i in(1,2,3) if o[i][1]!='REVIEW' and o[i][2]>.3])
    W=[(p.stem,float(C[p.stem]['L_得点']),float(C[p.stem]['R_得点']),round(float(C[p.stem]['R_mm'])-float(C[p.stem]['L_mm'])-RO[p.parent.name]['W'],2)) for p in F]; print('HIGHのコマ長とロール値の差 最大',max(W,key=lambda t:abs(t[3])),'弱い側<0.3のHIGH',[w for w in W if min(w[1:3])<.3])
    B=A[:24]
    for nm,mk in(('プロセス8',lambda:Pool(8)),('スレッド8',lambda:ThreadPool(8)),('スレッド4',lambda:ThreadPool(4))):
        with mk() as q: q.map(len,['a']*16); t=time.time(); q.map(m.pass1,B[:16],1); print(nm,'第1パス16枚 %.1f秒'%(time.time()-t))
    import ctypes; from ctypes import wintypes
    class PMC(ctypes.Structure): _fields_=[('cb',wintypes.DWORD),('pf',wintypes.DWORD)]+[(f'x{i}',ctypes.c_size_t) for i in range(8)]
    k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=wintypes.HANDLE; f=k.K32GetProcessMemoryInfo; f.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]; c=PMC(); c.cb=ctypes.sizeof(c); f(k.GetCurrentProcess(),ctypes.byref(c),c.cb); print('スレッド8での最大メモリ %.0fMB'%(c.x0/1e6))
