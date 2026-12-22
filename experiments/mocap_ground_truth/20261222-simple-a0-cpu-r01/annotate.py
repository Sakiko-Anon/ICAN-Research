import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from PIL import Image, ImageTk
import json, os, time

JOINTS=[s+'_'+j for s in 'LR' for j in 'shoulder elbow wrist hip knee ankle'.split()]
LABELS=[s+j for s in '左右' for j in '肩肘腕髋膝踝']
REASONS=dict(zip('none hand self stand crop blur identity no_landmark other'.split(),
                 '无 人手 木偶自身 支架 画外 模糊 左右不明 找不到连接点 其他'.split()))
VERSION='simple-a0-20261222-r01'
def write(p,data):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding='utf8')
    t.replace(p)

class App:
    def __init__(self,root,folder):
        self.root,self.folder=root,folder
        task=json.loads((folder/'task.json').read_text())
        self.order,self.role=task['order'],task['role']
        self.path=folder/('progress_'+self.role+'.json')
        state=json.loads(self.path.read_text(encoding='utf8')) if self.path.exists() else {}
        self.data=state.get('data',{})
        self.history=[]
        root.title('木偶关节试标  ·  '+self.role)
        root.geometry('1150x730')
        root.option_add('*Font',('{Microsoft YaHei UI}',10))
        bar=ttk.Frame(root,padding=8)
        bar.pack(fill='x')
        self.head=ttk.Label(bar,width=25)
        self.head.pack(side='left')
        for title,fn in [('上一张',lambda:self.load(self.i-1)),('下一张',lambda:self.load(self.i+1)),('全图',self.fit),('放大',lambda:self.zoom(1.4)),('缩小',lambda:self.zoom(1/1.4)),('撤销',self.undo),('导出',self.export)]:
            ttk.Button(bar,text=title,command=fn,width=7).pack(side='left',padx=2)
        self.msg=ttk.Label(bar,foreground='#007766')
        self.msg.pack(side='left')
        panel=ttk.Frame(root,padding=10)
        panel.pack(side='right',fill='y')
        ttk.Label(panel,text='按木偶自身左右选关节').pack()
        self.buttons=[]
        for k,name in enumerate(LABELS):
            b=tk.Button(panel,command=lambda k=k:self.select(k),width=11,relief='flat')
            self.buttons.append(b)
        for k in range(6):
            row=ttk.Frame(panel)
            row.pack()
            for b in (self.buttons[k],self.buttons[k+6]):
                b.pack(in_=row,side='left',padx=2,pady=1)
        self.current=ttk.Label(panel,foreground='#006699')
        self.current.pack(pady=5)
        self.status=tk.StringVar()
        self.conf=tk.StringVar()
        self.reason=tk.StringVar()
        for value,label in zip('VPOFU',['清楚','遮了一部分，仍能点','被挡住，不能点','关节在画外','无法确定']):
            ttk.Radiobutton(panel,text=value+'  '+label,value=value,variable=self.status,command=self.mode).pack(anchor='w')
        self.level=ttk.Combobox(panel,textvariable=self.conf,values=['H 稳定','M 不太稳'],state='readonly')
        self.level.pack(pady=3)
        ttk.Label(panel,text='主要原因').pack(anchor='w')
        ttk.Combobox(panel,textvariable=self.reason,values=list(REASONS.values()),state='readonly').pack()
        self.empty=ttk.Button(panel,text='确认无坐标',command=lambda:self.record(None,None))
        self.empty.pack(pady=5)
        ttk.Label(panel,text='V / P 选好状态后左键点图\n滚轮缩放 · 右键拖动\n蓝点仅为你自己的记录').pack()
        self.c=tk.Canvas(root,bg='#152233',highlightthickness=0,cursor='crosshair')
        self.c.pack(fill='both',expand=True)
        self.c.bind('<Configure>',lambda e:self.fit())
        self.c.bind('<MouseWheel>',lambda e:self.zoom(1.35 if e.delta>0 else 1/1.35,e.x,e.y))
        self.c.bind('<Button-3>',lambda e:setattr(self,'start',(e.x-self.x,e.y-self.y)))
        self.c.bind('<B3-Motion>',self.pan)
        self.c.bind('<Button-1>',self.click)
        root.bind('<Control-z>',lambda e:self.undo())
        self.load(state.get('i',0))

    def load(self,i):
        if not 0<=i<len(self.order): return
        self.i=i
        self.alias=self.order[i]
        self.rows=self.data.setdefault(self.alias,{})
        self.im=Image.open(self.folder/(self.alias+'.png')).convert('RGB')
        self.fit()
        self.select(next((k for k,j in enumerate(JOINTS) if j not in self.rows),0))

    def select(self,k):
        self.k=k
        r=self.rows.get(JOINTS[k],{})
        self.status.set(r.get('status','V'))
        self.conf.set('M 不太稳' if r.get('confidence')=='M' else 'H 稳定')
        self.reason.set(REASONS[r.get('reason',['none'])[0]])
        self.current.config(text='正在标 · '+LABELS[k])
        self.head.config(text=f'{self.role}   第 {self.i+1}/12 张    已标 {sum(map(len,self.data.values()))}/144')
        for i,b in enumerate(self.buttons):
            a=self.rows.get(JOINTS[i],{})
            b.config(text=LABELS[i]+'  '+a.get('status','—')+(a.get('confidence') or ''),bg='#83d9df' if i==k else '#e6edf2')
        self.mode()
        self.draw()

    def mode(self):
        point=self.status.get() in 'VP'
        self.level.config(state='readonly' if point else 'disabled')
        self.empty.config(state='disabled' if point else 'normal')
        if self.status.get()=='F': self.reason.set('画外')
        elif self.status.get()=='V' or self.reason.get()=='画外': self.reason.set('无')

    def save(self):
        try:
            write(self.path,dict(i=self.i,data=self.data))
            self.msg.config(text='已自动保存')
        except OSError as e:
            self.msg.config(text='保存失败')
            messagebox.showerror('请检查文件夹写权限',str(e))
            raise

    def record(self,x,y):
        s=self.status.get()
        reason=next(k for k,v in REASONS.items() if v==self.reason.get())
        if s!='V' and reason=='none': return messagebox.showwarning('还差一步','请选择主要原因')
        joint=JOINTS[self.k]
        self.history.append((self.i,self.k,self.rows.get(joint)))
        self.rows[joint]=dict(image_alias=self.alias,joint=joint,status=s,x=x,y=y,
            confidence=self.conf.get()[0] if x is not None else None,reason=[reason],context_used=False,note='')
        self.save()
        self.select(next(((self.k+d)%12 for d in range(1,13) if JOINTS[(self.k+d)%12] not in self.rows),self.k))

    def undo(self):
        if not self.history: return
        i,k,r=self.history.pop()
        if i!=self.i: self.load(i)
        if r: self.rows[JOINTS[k]]=r
        else: self.rows.pop(JOINTS[k])
        self.save()
        self.select(k)

    def export(self):
        for i,a in enumerate(self.order):
            if any(j not in self.data.get(a,{}) for j in JOINTS):
                self.load(i)
                return messagebox.showwarning('还有空项','已跳到缺项，请补齐后导出')
        p=self.folder/f'{self.role}_{time.time_ns()}.json'
        write(p,dict(version=VERSION,annotator=self.role,rows=[self.data[a][j] for a in self.order for j in JOINTS]))
        messagebox.showinfo('导出成功',str(p))

    def fit(self):
        w,h=self.c.winfo_width(),self.c.winfo_height()
        self.z=min(w/1920,h/1080)
        self.x,self.y=(w-1920*self.z)/2,(h-1080*self.z)/2
        self.draw()

    def zoom(self,f,x=None,y=None):
        if x is None: x,y=self.c.winfo_width()/2,self.c.winfo_height()/2
        f=min(10,max(.15,self.z*f))/self.z
        self.x,self.y=x+(self.x-x)*f,y+(self.y-y)*f
        self.z*=f
        self.draw()

    def pan(self,e):
        self.x,self.y=e.x-self.start[0],e.y-self.start[1]
        self.draw()

    def click(self,e):
        if self.status.get() not in 'VP': return
        x,y=(e.x+.5-self.x)/self.z-.5,(e.y+.5-self.y)/self.z-.5
        if -.5<=x<1919.5 and -.5<=y<1079.5:
            self.record(max(0,min(1919,x)),max(0,min(1079,y)))

    def draw(self):
        c,z=self.c,self.z
        img=self.im.transform((c.winfo_width(),c.winfo_height()),Image.Transform.AFFINE,
            (1/z,0,-self.x/z,0,1/z,-self.y/z),Image.Resampling.BILINEAR,fillcolor='#152233')
        self.photo=ImageTk.PhotoImage(img)
        c.delete('all')
        c.create_image(0,0,image=self.photo,anchor='nw')
        for j,r in self.rows.items():
            if r['x'] is None: continue
            x,y=self.x+(r['x']+.5)*z,self.y+(r['y']+.5)*z
            c.create_oval(x-5,y-5,x+5,y+5,outline='#00ceff',width=2)
            c.create_text(x+8,y-9,text=LABELS[JOINTS.index(j)],fill='#0062ff',anchor='w')

if __name__=='__main__':
    root=tk.Tk()
    app=App(root,Path(__file__).resolve().parent)
    root.mainloop()
