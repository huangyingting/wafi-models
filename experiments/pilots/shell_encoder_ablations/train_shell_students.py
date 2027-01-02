from shell_ablation_shared import *
from wafi_models.waf_attack.student_ngram_mlp import WafiAttackStudent
from wafi_models.waf_attack.features import FeatureSpec,hash_ngrams


class Student(WafiAttackStudent):
    def __init__(self,name):
        self.n=1 if name=="unigram" else 5
        self.buckets={"tiny":256,"medium":4096}.get(name,65536)
        self.rate=0 if name=="nodrop" else .4
        self.fold=name!="case"
        super().__init__(num_buckets=self.buckets)
        self.syntax=nn.Linear(96,8)

    def pool(self,x):
        g=grams(lower(x) if self.fold else x,self.n).flatten(1)
        valid=g!=0
        if self.training and self.rate:
            valid=valid & (torch.rand(g.shape,device=x.device)>=self.rate)
        count=valid.sum(1)
        idx=((g[valid]-1)&(self.buckets-1)).int()
        short=x[:,1:].ne(0).sum(1)==0 if self.n>1 else x[:,0]==257
        # Match hash_ngrams' singleton fallback bucket for empty or one-byte values.
        if not self.training:
            valid[:,0]|=short
            idx=((g.masked_fill(short[:,None],1)[valid]-1)&(self.buckets-1)).int()
            count=valid.sum(1)
        offsets=count.cumsum(0)-count
        total=F.embedding_bag(idx,self.emb.weight,offsets,mode="sum")/count.clamp_min(1).sqrt()[:,None]
        peak=F.embedding_bag(idx,self.emb.weight,offsets,mode="max")
        return torch.cat([total,peak],1)

    def forward(self,x):
        pooled=self.pool(x)
        h=F.silu(self.fc1(pooled))
        score=(self.fc2(h)+self.skip(pooled))[:,:1]
        return h,score,self.syntax(h)


def validate():
    model=Student('student').eval()
    fields=[b"",b"a",b"data",b"Case + Case",bytes(range(256)),b"content"*70]
    x=torch.from_numpy(tensorize(fields)).int()
    grams0=[hash_ngrams(v,FeatureSpec()) for v in fields]
    starts=np.cumsum(list(map(len,grams0)))-list(map(len,grams0))
    actual=model(x)[1].flatten()
    reference=WafiAttackStudent.forward(model,torch.from_numpy(np.concatenate(grams0)),torch.tensor(starts))[:,0]
    assert torch.allclose(actual,reference,atol=1e-5),abs(actual-reference).max()
    print("reference logits",float((actual-reference).detach().abs().max()),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.07)
    validate()
    data=Fields()
    for name in sys.argv[1:]:
        torch.manual_seed(SEED)
        data.fit(Student(name),name,lr=.004 if name=="fastlr" else .002,syntax=name=="student_syntax")
