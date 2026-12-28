# 設計 1.4 で変えた処理の確認: 縮尺、色空間、位相の狂い、混在、基準不足、位置の保存、四隅の指定、メモリ
import importlib.util,sys,io,ctypes,collections,tempfile,numpy as np,cv2; sys.dont_write_bytecode=True
from pathlib import Path; from multiprocessing import Pool
from PIL import Image,ImageCms
R=Path(__file__).resolve().parents[2]; sp=importlib.util.spec_from_file_location('refimpl',R/'AI処理結果_opus/参照実装.py'); m=importlib.util.module_from_spec(sp); sys.modules['refimpl']=m; sp.loader.exec_module(m)
P,D=m.P,m.D; load0=m.load_image
def mem():
    from ctypes import wintypes as w
    class C(ctypes.Structure): _fields_=[('cb',w.DWORD),('pf',w.DWORD)]+[(f'x{i}',ctypes.c_size_t) for i in range(8)]
    k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=w.HANDLE; f=k.K32GetProcessMemoryInfo; f.argtypes=[w.HANDLE,ctypes.c_void_p,w.DWORD]; c=C(); c.cb=ctypes.sizeof(c); f(k.GetCurrentProcess(),ctypes.byref(c),c.cb); return c.x0/1e6
def L(r): return r['L'].astype(np.float32)
def mids(e): return np.array([e[k]['pos']+e[k]['bow']*(1 if k in 'LR' else 2/3) for k in 'LRTB'])
def corners(r,e): return r['M']([[e['L']['pos'],e['T']['pos']],[e['R']['pos'],e['T']['pos']],[e['R']['pos'],e['B']['pos']],[e['L']['pos'],e['B']['pos']]])
def info(r,d=0): return dict(r['info'],**{k:tuple(x+d for x in r['info'][k]) for k in('vis','film')})     # d: 格子の原点をずらす量
def first(p): r=m.pass1(p); r['mem']=mem(); return r
def scaled(a):
    r,ro,f=a; im,co=load0(r['path']); v=cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_CUBIC); m.load_image=lambda _:(v,co)
    x=m.pass1(r['path']); m.load_image=load0
    if 'error' in x: return f,x['error'],None,mem()
    d=m.decide(L(x),x['u0'],x['u1'],x['c0'],ro,None,x['info']); d0=m.decide(L(r),r['u0'],r['u1'],r['c0'],ro,None,r['info'])
    return f,d0['conf']+'→'+d['conf'],float(np.hypot(*(((corners(x,d['edges'])+.5)/f-.5)-corners(r,d0['edges'])).T).max()/r['info']['px_per_mm']),mem()
def phase(a):
    r,ro=a; o=[]; e0=mids(m.decide(L(r),r['u0'],r['u1'],r['c0'],ro,None,r['info'])['edges'])
    for d in np.arange(0,P,.25): x=m.decide(L(r),r['u0'],r['u1'],r['c0'],dict(ro,phi=(ro['phi']+d)%P),None,r['info']); o.append((round(float(d),2),x['conf'],float(abs(mids(x['edges'])-e0)[:2].max()),Path(r['path']).stem))
    return o
def full(lin,r,e,perf=False): s,pr,_,_=m.measure_tone(m.lum_strip(lin,r['M'],r['u0'],r['u1']),r['u0'],e,m.TONE); return m.render_full(lin,r['M'],r['info'],e,s,pr,m.TONE,perf)
def preview(a):   # プレビューと書き出しの差(8bit換算)
    import time; r,ro=a; im,co=load0(r['path']); lin=m.linear_gray(im,co); e=m.decide(L(r),r['u0'],r['u1'],r['c0'],ro,None,r['info'])['edges']; st=m.lum_strip(lin,r['M'],r['u0'],r['u1']); s,pr,_,_=m.measure_tone(st,r['u0'],e,m.TONE); o=[Path(r['path']).stem]
    for perf in(False,True):
        t=time.time(); p=m.render_preview(st,r['u0'],e,s,pr,m.TONE,perf); t=time.time()-t; f=cv2.resize(np.float32(m.render_full(lin,r['M'],r['info'],e,s,pr,m.TONE,perf)),p.shape[::-1],interpolation=cv2.INTER_AREA); o+=[round(float(abs(p-f).mean()*255),2),round(t,3)]
    return o
def other(a):
    r,ro,k=a; e=m.decide(L(r),r['u0'],r['u1'],r['c0'],ro,None,r['info']); im,co=load0(r['path']); lin=m.linear_gray(im,co)
    if k=='srgb':     # P3 → sRGB のPNGに変換して同じ仕上がりになるか
        pr=ImageCms.ImageCmsProfile(io.BytesIO(m.pillow_heif.open_heif(str(r['path'])).info['icc_profile'])); q=Path(tempfile.mkdtemp())/'x.png'; ImageCms.profileToProfile(Image.fromarray(im),pr,ImageCms.createProfile('sRGB')).save(q); l2=m.linear_gray(*load0(q)); q.unlink(); q.parent.rmdir(); z=[]
        for y in(lin,l2): z.append(full(y,r,e['edges']))
        return k,float(abs(z[0]-z[1]).mean()*255)
    if k=='px':       # 格子の原点が1孔ずれても、保存した位置から同じ枠になるか
        c=e['coarse']['c']; px=r['M']([[c,D/2]])[0]; M2=lambda uv:r['M'](np.asarray(uv,float)-[P,0]); n1,n2=m.u_of_px(r['M'],px),m.u_of_px(M2,px)
        a1=m.decide(L(r),r['u0'],r['u1'],r['c0'],ro,n1,info(r)); a2=m.decide(L(r),r['u0']+P,r['u1']+P,dict(r['c0'],c=r['c0']['c']+P),ro,n2,info(r,P)); return k,float(abs(mids(a2['edges'])[:2]-P-mids(a1['edges'])[:2]).max())
    q=corners(r,e['edges']); y=full(lin,r,e['edges'])
    g,h=q[1]-q[0],q[2]-q[1]
    if g[0]*h[1]-g[1]*h[0]<0: q=q[::-1]
    o=int(np.argmin(q.sum(1))); q=np.roll(q,-o,0); z=m.render_quad(lin,q,m.TONE); w=(720,480); y,z=cv2.resize(y,w,interpolation=3),cv2.resize(z,w,interpolation=3)
    return k,z.shape[1]/z.shape[0],max(float(np.corrcoef(y.ravel(),np.rot90(z,t).ravel())[0,1]) for t in(0,2))
if __name__=='__main__':   # 引数に「残り」を付けると、時間のかかる縮尺と位相の試験を省く
    F=m.sample_paths(R/'Samples')
    quick='残り' in sys.argv
    with Pool(6) as po:
        A=po.map(first,F,1); print('第1パスの最大メモリ(1プロセス) %.0fMB'%max(r['mem'] for r in A)); G=collections.defaultdict(list); [G[r['path'].parent.name].append(r) for r in A]; RO={k:m.roll_values(v) for k,v in G.items()}; J=[(r,RO[r['path'].parent.name]) for r in A]
        H=[j for j in J if m.decide(L(j[0]),j[0]['u0'],j[0]['u1'],j[0]['c0'],j[1],None,j[0]['info'])['conf']=='HIGH']
        a=po.map_async(scaled,[(*j,f) for j in H[::4][:0 if quick else None] for f in(.35,.5,1.42,2)],1); b=po.map_async(phase,H[::3][:0 if quick else None],1); c=po.map_async(other,[(*j,k) for j in H[::9] for k in('srgb','px','quad')],1)
        X=a.get()
        for f in(() if quick else (.35,.5,1.42,2)): x=[z for z in X if z[0]==f]; print('縮尺',f,'失敗',sum(z[2] is None for z in x),'/',len(x),'最大ずれ%.2fmm'%max([z[2] for z in x if z[2] is not None] or [-1]),collections.Counter(z[1] for z in x),'メモリ%.0fMB'%max(z[3] for z in x))
        x=[z for o in b.get() for z in o]; print('位相を狂わせた %d通り'%len(x),collections.Counter(z[1] for z in x),'要確認にならず0.3mm超:',[z for z in x if z[1]!='REVIEW' and z[2]>.3])
        for z in c.get(): print(*z)
        z=po.map(preview,J[::3],1); print('プレビューと書き出しの平均差(8bit) 最大: 通常 %.2f / 送り穴まで %.2f、作成時間 最大%.2f秒'%(max(x[1] for x in z),max(x[3] for x in z),max(max(x[2],x[4]) for x in z)),sorted(z,key=lambda x:-x[1])[:3])
    d=Path(tempfile.mkdtemp()); g=np.tile(np.linspace(0,1,512),(64,1)); m.save_gray(d/'a.jpg',g,m.taken_at(F[0])); m.save_gray(d/'a.tif',g,m.taken_at(F[0]),16)
    for n in('a.jpg','a.tif'):
        im=Image.open(d/n); x=im.getexif(); print(n,im.mode,np.asarray(im).max(),'日時',x.get_ifd(0x8769).get(0x9003),'GPS',bool(x.get_ifd(0x8825)),'ICC',ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']))).strip())
        if n=='a.jpg': y=np.asarray(ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB')); print('sRGBへ変換したときの差 最大',int(abs(y[...,0].astype(int)-np.asarray(im)).max()))
        im.close(); (d/n).unlink()
    d.rmdir()
    import copy
    for name in ('fs002','fs003'):
        for n in(1,2,3):
            g=[r for r in G[name] if min(r['e0'][k]['s'] for k in 'LR')>=.3 and r['c0']['score']-r['c0']['alt']>.5]; v=[dict(r) for r in G[name]]; ids={id(r) for r in g[:n]}
            for i,r in enumerate(G[name]):
                if id(r) in ids: v[i]['e0']=copy.deepcopy(r['e0']); [v[i]['e0'][k].update(pos=r['e0'][k]['pos']+1.5) for k in 'LR']
            z=m.roll_values(v); print(name,n,'枚の位相を1.5mmずらす: 警告',z['mixed'],'位相',z['phi'],'元',round(RO[name]['phi'],2))
    z=m.roll_values(G['fs002'][-8:]); print('基準不足:',z['n'],z['phi'],collections.Counter(m.decide(L(r),r['u0'],r['u1'],r['c0'],z,None,r['info'])['conf'] for r in G['Samples'][:8]))
