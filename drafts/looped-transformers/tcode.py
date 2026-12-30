import sys; sys.path[:0]=["exp","nb"]; from looped import *; from e2 import *
import copy
torch.set_num_threads(3)
base=Ord(2); base.load_state_dict(torch.load("exp/ord2.pt"))
class Emb(nn.Module):
    def __init__(s,b): super().__init__(); s.pos,s.note=b.pos,b.note
    def forward(s,f): return s.pos.weight[None]+s.note(f)
def mk(): b=copy.deepcopy(base); return Looped(Emb(b),list(b.b),b.n,b.head,1,2)
f,r,h=batch(3000,torch.Generator().manual_seed(99)); m=mk()
print("one pass identical",torch.equal(m(f,1)[-1],base(f,1)))
A=lambda m,T:round((m(f,T)[-1].argmax(-1)==r).float().mean().item(),3)
with torch.no_grad(): print("before",[A(m,T) for T in (1,2,4,8)])
g=torch.Generator().manual_seed(1); opt=torch.optim.AdamW(m.parameters(),lr=1e-3); torch.manual_seed(0)
for i in range(600): x,y,_=batch(128,g); train_step(m,opt,x,y)
with torch.no_grad(): print("SFT",[A(m,T) for T in (1,2,3,4,8,16)])
a,p=think(m,f[:200]); print("think",p,(a==r[:200]).float().mean().item())
m=mk(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
for i in range(600):
    x,y,_=batch(128,g); s=m(x,4); ans=torch.multinomial(s[-1].detach().softmax(-1).flatten(0,1),8,replacement=True).view(*y.shape,8)
    L=rl_loss(s,ans,(ans==y[...,None]).float()); opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
with torch.no_grad(): print("RL",[A(m,T) for T in (1,2,3,4,8)])
# truncation: gradients
m=mk(); 
def gr(k): m.zero_grad(); sft_loss(m(f[:64],6,k)[-1:],r[:64]).backward(); return torch.cat([p.grad.flatten() for p in m.core.parameters()])
full=gr(None); print("cos",[round(F.cosine_similarity(gr(k),full,0).item(),3) for k in (1,2,4,6,9)])
for bad in ((1,1),(2,1),(0,5)):
    try: Looped(Emb(base),list(base.b),base.n,base.head,*bad); print("no error",bad)
    except ValueError as e: print("ok",e)
try: m(f[:2],0)
except ValueError as e: print("ok",e)
