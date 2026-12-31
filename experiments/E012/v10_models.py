"""Small educational decoder variants, no external weights or tokenizers."""
import torch
from torch import nn
import torch.nn.functional as F


def linear(a,b):
    return nn.Linear(a,b,bias=False)


def rotary(x):
    a,b=x.chunk(2,-1)
    angle=torch.outer(torch.arange(x.size(-2),device=x.device).float(),
                      10000.0**(-torch.arange(a.size(-1),device=x.device).float()/a.size(-1)))
    return torch.cat((a*angle.cos()-b*angle.sin(),b*angle.cos()+a*angle.sin()),-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self,d,latent):
        super().__init__()
        self.latent=latent
        self.q=linear(d,d)
        self.kv=nn.Sequential(linear(d,d//4),nn.RMSNorm(d//4),linear(d//4,2*d)) if latent else linear(d,d)

        self.out=linear(d,d)

    def forward(self,x):
        batch,t,d=x.shape
        def heads(v):
            return v.reshape(batch,t,-1,64).transpose(1,2)
        q=heads(self.q(x))
        k,v=map(heads,self.kv(x).chunk(2,-1))
        if not self.latent:
            k,v=(z.repeat_interleave(2,dim=1) for z in (k,v))
        y=F.scaled_dot_product_attention(rotary(q),rotary(k),v,is_causal=True)
        return self.out(y.transpose(1,2).reshape(batch,t,d))



class FFN(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.up=linear(d,2*h)
        self.down=linear(h,d)

    def forward(self,x):
        a,b=self.up(x).chunk(2,-1)
        return self.down(F.silu(a)*b)


class Experts(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.router=linear(d,4)
        self.shared=FFN(d,d//2)
        self.experts=nn.ModuleList(FFN(d,d//2) for _ in range(4))

    def forward(self,x):
        scores,indices=self.router(x).topk(2,-1)
        weights=scores.new_zeros(*x.shape[:-1],4).scatter(-1,indices,scores.softmax(-1))
        # Dense evaluation, sparse weighting. No expert parallelism.
        return self.shared(x)+sum(e(x)*weights[...,i:i+1] for i,e in enumerate(self.experts))


class Block(nn.Module):
    def __init__(self,d,latent,moe):
        super().__init__()
        self.a=nn.RMSNorm(d)
        self.b=nn.RMSNorm(d)
        self.attn=Attention(d,latent)
        self.ff=Experts(d) if moe else FFN(d,3*d)

    def forward(self,x):
        x=x+self.attn(self.a(x))
        return x+self.ff(self.b(x))


class Decoder(nn.Module):
    def __init__(self,kind,d=128,depth=6):
        super().__init__()
        if kind not in ("llama","deepseek") or d%128:
            raise ValueError("Invalid architecture")
        latent=kind=="deepseek"
        self.embed=nn.Embedding(1024,d)
        self.layers=nn.ModuleList(Block(d,latent,latent and i>0) for i in range(depth))
        self.norm=nn.RMSNorm(d)
        self.head=linear(d,1024)

    def forward(self,x):
        x=self.embed(x)
        for layer in self.layers:
            x=layer(x)
        return self.head(self.norm(x))
