"""One controlled change at a time to the byte encoder, with identical train batches."""
from shell_ablation_shared import *


class Sequence(Encoder):
    def __init__(self,name):
        self.name=name
        is_cnn=name.startswith('cnn')
        super().__init__("cnn" if is_cnn else "transformer")
        self.size=32
        if name=="wide":
            self.size=64
            self.emb=nn.Embedding(258,64,padding_idx=0)
            self.blocks=nn.ModuleList([Attention(64),Attention(64)])
            self.norm=nn.LayerNorm(64)
            self.proj=nn.Sequential(nn.Linear(128,64),nn.GELU())
            angle=torch.arange(512)[:,None]*torch.exp(-np.log(10000.)*torch.arange(32)/32)
            self.pos=torch.cat([angle.sin(),angle.cos()],1)
        if name in ("ngram_t","frozen_t","ngram_cnn"):
            self.ngram=nn.Embedding(65537,32,padding_idx=0)
            if name=="frozen_t":
                self.ngram.requires_grad_(False)
        if name in ("rope","rope_near","near"):
            p=torch.arange(512)
            a=p[:,None]*torch.exp(-np.log(10000.)*torch.arange(4)/4)
            self.register_buffer("cs",a.cos(),persistent=False)
            self.register_buffer("ss",a.sin(),persistent=False)
            self.register_buffer("near",(p[:,None]-p[None,:]).abs()<=16,persistent=False)

    def attend(self,layer,z,ok):
        n=z.shape[1]
        q,k,v=layer.qkv(layer.ln(z)).reshape(len(z),n,3,4,8).permute(2,0,3,1,4).unbind(0)
        mask=ok[:,None,None,:]
        if self.name!="near":
            def rotate(a):
                c,s=self.cs[:n],self.ss[:n]
                x,y=a.chunk(2,dim=-1)
                return torch.cat([x*c-y*s,x*s+y*c],-1)
            q,k=rotate(q),rotate(k)
        if self.name!="rope":mask=mask&self.near[:n,:n]
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        z=z+layer.out(a.transpose(1,2).reshape_as(z))
        return z+layer.ff(z)

    def forward(self,x):
        if self.name in ("cnn_lower","t_lower"):
            x=lower(x)
        ok=x.ne(0)
        z=self.emb(x)
        if hasattr(self,"ngram"):
            ix=grams(lower(x))
            if self.training:
                ix=ix.masked_fill(torch.rand(ix.shape,device=x.device)<.4,0)
            z=z+.5*self.ngram(ix).sum(2)
        if self.cnn:
            for conv in self.blocks:
                z=z+F.gelu(conv((z*ok[...,None]).transpose(1,2)).transpose(1,2))
        else:
            if self.name not in ("rope","rope_near"):
                z=z+.35*self.pos[:x.size(1)]
            for layer in self.blocks:
                if self.name in ("rope","near","rope_near"):
                    z=self.attend(layer,z,ok)
                else:
                    z=layer(z,ok)
        z=self.norm(z)
        total=(z*ok[...,None]).sum(1)
        count=ok.sum(1,keepdim=True)
        avg=total/(count.sqrt() if self.name=="sqrt" else count)
        peak=z.masked_fill(~ok[...,None],-torch.inf).amax(1)
        h=self.proj(torch.cat([avg,peak],1))
        return h,self.cls(h),self.syntax(h)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.08)
    data=Fields()
    for name in sys.argv[1:]:
        torch.manual_seed(SEED)
        net=Sequence(name)
        data.fit(net,name,epochs=14 if name=="longer" else 7)
