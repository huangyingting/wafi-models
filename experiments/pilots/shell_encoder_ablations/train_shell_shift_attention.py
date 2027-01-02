"""Same parameter count as vanilla attention. Give each token adjacent byte channels directly."""
from shell_ablation_shared import *
from train_shell_byte_encoders import Sequence


class Shift(Sequence):
    def __init__(self):
        super().__init__("shift")

    def forward(self,x):
        valid=x.ne(0)
        z=self.emb(x)
        a,b,c,d=z.chunk(4,dim=-1)
        def lag(t,n):
            return F.pad(t,(0,0,n,0))[:,:x.shape[1]]
        shifted=torch.cat((a,lag(b,1),lag(c,2),lag(d,3)),dim=-1)
        z=(z+shifted)*.70710678+.35*self.pos[:x.shape[1]]
        for block in self.blocks:z=block(z,valid)
        z=self.norm(z)
        avg=(z*valid[...,None]).sum(1)/valid.sum(1,keepdim=True)
        peak=z.masked_fill(~valid[...,None],-torch.inf).amax(1)
        h=self.proj(torch.cat((avg,peak),1))
        return h,self.cls(h),self.syntax(h)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.06)
    data=Fields()
    for name in ("shift","sqrt"):
        torch.manual_seed(SEED)
        model=Shift() if name=="shift" else Sequence("sqrt")
        data.fit(model,name)
