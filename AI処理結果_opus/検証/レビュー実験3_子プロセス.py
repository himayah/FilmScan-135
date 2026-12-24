# pythonw から子プロセスを起動しても黒いウィンドウが出ないか
import sys,time,ctypes
from concurrent.futures import ProcessPoolExecutor
def f(x): time.sleep(1.5); return sys.executable,sys.stdout is None
def cons():
    o=[]
    def cb(h,_):
        b=ctypes.create_unicode_buffer(99); u.GetClassNameW(h,b,99)
        if b.value in('ConsoleWindowClass','CASCADIA_HOSTING_WINDOW_CLASS') and u.IsWindowVisible(h): o.append(h)
        return True
    u=ctypes.windll.user32; u.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool,ctypes.c_void_p,ctypes.c_void_p)(cb),0); return len(o)
if __name__=='__main__':
    a=cons()
    with ProcessPoolExecutor(4) as p: r=p.map(f,range(4)); n=0; t=time.time(); 
    # map は遅延なく投入済み。別に実行中の数を測る
    with ProcessPoolExecutor(4) as p:
        g=[p.submit(f,i) for i in range(4)]
        while not all(x.done() for x in g): n=max(n,cons()); time.sleep(.05)
    open(sys.argv[1],'w').write(f'before {a} during {n} {g[0].result()}')
