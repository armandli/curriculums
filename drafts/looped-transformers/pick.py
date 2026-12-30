import sys; sys.path.insert(0,"../exp"); from gen import *
f,r,h=batch(20000,torch.Generator().manual_seed(3)); k=(f==torch.arange(16)).sum(1); m=h.max(1).values
A=next(i for i in range(20000) if m[i]==10 and k[i]==3 and h[i,0]==7); B=next(i for i in range(20000) if m[i]==3 and k[i]==5)
print("LONG",f[A].tolist(),h[A].tolist()); print("SHORT",f[B].tolist(),h[B].tolist())
