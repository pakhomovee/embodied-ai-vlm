"""Single-actor inference. Each renderer owns a latest-frame slot and one FIFO."""
from collections import Counter,deque
import numpy as np
import os,queue,threading,time,traceback
from runstate import gpu

FRAME=(2,144,192,3)
# 1 RGB pair, 4 latest public states, 16 causal motor pairs, reply.
META=4*7+16*11
NBYTE=int(np.prod(FRAME))
STRIDE=NBYTE+4*(META+30*6)
def shared(ctx,n):
    return ctx.RawArray('B',n*STRIDE)
class Mailbox:
    def __init__(self,buf,i):
        start=i*STRIDE
        self.rgb=np.ndarray(FRAME,np.uint8,buffer=buf,offset=start)
        self.data=np.ndarray((META,),np.float32,buffer=buf,offset=start+NBYTE)
        self.reply=np.ndarray((30,1,6),np.float32,buffer=buf,offset=start+NBYTE+META*4)
    def write(self,rgb,obs,motor):
        self.rgb[:]=rgb
        self.data[:28]=obs.reshape(-1)
        self.data[28:]=motor.reshape(-1)

class Engine:
    def __init__(self,weights,n,device):
        import torch
        from network import model
        torch.backends.cudnn.conv.fp32_precision='ieee'
        torch.backends.cuda.matmul.fp32_precision='ieee'
        torch.backends.cudnn.deterministic=True
        self.device=device
        self.torch=torch
        self.net=model(device,weights)
        self.n=n
        self.cache=torch.zeros(n+4,3,2,108,192,device=device)
        self.graphs={}
        self.widths=(1,2,3,4) if os.getenv('PILOT_EXACT_WIDTHS')=='1' else (1,4)
        self.stream=torch.cuda.Stream(priority=-1) if self.device=='cuda' else None
        self.steps=np.zeros(n,dtype=int)
        if self.stream:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream),torch.inference_mode():
                for size in self.widths:
                    args=self.args(size,False)
                    args[-1][:,0].copy_(torch.arange(size,device=device))
                    for _ in range(3):self.run(*args)
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=self.stream):
                        answer=self.run(*args)
                    self.graphs[size]=(graph,args,answer,self.args(size,True))
                self.cache.zero_()
            self.stream.synchronize()

    def args(self,size,host):
        torch=self.torch
        options={'device':'cpu','pin_memory':True} if host else {'device':self.device}
        return (torch.zeros(size,*FRAME,dtype=torch.uint8,**options),
          torch.zeros(size,META,dtype=torch.float32,**options),
          torch.zeros(size,3,dtype=torch.int64,**options))

    def run(self,rgb,data,meta):
        t=self.torch
        n=rgb.shape[0]
        ids=meta[:,0].contiguous()
        current=self.net.images(rgb)
        old=self.cache.index_select(0,ids)
        padded=t.where(meta[:,2].view(-1,1,1,1,1).bool(),current[:,None],old)
        feats=t.cat((padded,current[:,None]),dim=1)
        states=data[:,:28].reshape(n,4,1,7)
        motor=data[:,28:].reshape(n,1,16,11)
        y=self.net.decode(feats,states,meta[:,1],motor=motor,aux=False)
        self.cache.index_copy_(0,ids,feats[:,1:].contiguous())
        return y

    def batch(self,items,slots):
        n=len(items)
        size=n if n in self.widths else 4
        if self.stream:
            graph,args,answer,cpu=self.graphs[size]
        else:
            cpu=self.args(size,False)
        rgb,data,meta=(q.numpy() for q in cpu)
        for j,(idx,tid,k) in enumerate(items):
            if k==0:self.steps[idx]=0
            if self.steps[idx]!=k:raise RuntimeError(f'out-of-order stream {idx}: {k}')
            self.steps[idx]+=5
            rgb[j]=slots[idx].rgb;data[j]=slots[idx].data
            meta[j]=[idx,tid,int(not k)]
        for j in range(n,size):meta[j]=[self.n+j,0,1]
        if self.stream:
            for dest,src in zip(args,cpu,strict=True):dest.copy_(src,non_blocking=True)
            graph.replay()
            return answer[:n].cpu().numpy()
        return self.run(*cpu)[:n].numpy()

    def infer(self,items,slots):
        import contextlib
        t=self.torch
        ctx=t.cuda.stream(self.stream) if self.stream else contextlib.nullcontext()
        with t.inference_mode(),ctx:
            return np.concatenate([self.batch(items[i:i+4],slots) for i in range(0,len(items),4)])

class Server:
    def __init__(self,weights,q,returns,buf):
        import torch
        self.device='cuda' if gpu()['free_mib']>=4000 else 'cpu'
        torch.set_num_threads(1 if self.device=='cuda' else 4)
        self.engine=Engine(weights,len(returns),self.device)
        self.slots=[Mailbox(buf,i) for i in range(len(returns))]
        self.queue=q;self.returns=returns
        self.summary=Counter();self.latency=deque(maxlen=10000)
        self.thread=threading.Thread(target=self.serve,daemon=True)
    def serve(self):
        while True:
            head=self.queue.get()
            if head is None:return
            calls=[head]
            # At most one short wait per batch. Never wait on a full set.
            end=time.monotonic()+float(os.environ.get('PILOT_WAIT_MS','.32'))*.001
            while len(calls)<min(4,len(self.returns)):
                try:
                    if time.monotonic()<end:calls.append(self.queue.get(timeout=max(0.,end-time.monotonic())))
                    else:calls.append(self.queue.get_nowait())
                except queue.Empty:break
            try:
                start=time.monotonic();answers=self.engine.infer(calls,self.slots)
                self.latency.append(time.monotonic()-start);self.summary[len(calls)]+=1
                for (i,_,_),row in zip(calls,answers):
                    self.slots[i].reply[:]=row
                    self.returns[i].put(None)
            except Exception:
                msg=traceback.format_exc()
                for i,_,_ in calls:self.returns[i].put(msg)
    def shutdown(self):
        self.queue.put(None);self.thread.join()
        return dict(device=self.device,batch_counts=dict(self.summary),latency_ms=np.percentile(np.asarray(self.latency)*1e3,[50,95,100]) if self.latency else [],
          precision='FP32',cuda_graphs=sorted(self.engine.graphs),rgb_bytes_per_decision=NBYTE)
