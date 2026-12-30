import sys; sys.path[:0]=["exp","nb"]; from looped import *; from e2 import *
import copy
torch.set_num_threads(2)
base=Ord(2); base.load_state_dict(torch.load("exp/ord2.pt"))
class Emb(nn.Module):
    def __init__(s,b): super().__init__(); s.pos,s.note=b.pos,b.note
    def forward(s,f): return s.pos.weight[None]+s.note(f)
f,r,h=batch(3000,torch.Generator().manual_seed(99))
seed=int(sys.argv[1])
for rnd in (0,1):
  for every in (0,1):
    for cut in (None,4,2):
      if not rnd and cut==4: continue
      b=copy.deepcopy(base); m=Looped(Emb(b),list(b.b),b.n,b.head,1,2); opt=torch.optim.AdamW(m.parameters(),lr=1e-3); g=torch.Generator().manual_seed(seed)
      for i in range(600):
        for pg in opt.param_groups: pg["lr"]=1e-3*min(1,(i+1)/50)*(.5+.5*math.cos(math.pi*i/600))+1e-6
        x,y,_=batch(128,g); T=int(torch.randint(1,9,(),generator=g)) if rnd else 4
        s=m(x,T,cut); L=sft_loss(s,y,every=bool(every)); opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
      with torch.no_grad(): S=m(f,16); print("random" if rnd else "fixed4","every" if every else "last","cut",cut,[round((S[t-1].argmax(-1)==r).float().mean().item(),3) for t in range(1,17)],flush=True)
