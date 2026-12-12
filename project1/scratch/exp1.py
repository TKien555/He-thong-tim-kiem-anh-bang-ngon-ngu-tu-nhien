import sys,numpy as np,pandas as pd
sys.path.insert(0,'.')
import search as S
from evaluate import build_query_set_A
m=pd.read_csv('outputs/metadata.csv')
E=np.load('outputs/embeddings.npz',allow_pickle=True)['embeddings'].astype('float32')
qs=build_query_set_A(m,30)
ids=m.image_id.values
gt=np.array([list(q['relevant_ids'])[0] for q in qs])
gi=np.array([np.where(ids==g)[0][0] for g in gt])
def ev(V,name):
    sc=V@E.T
    rank=(sc>sc[np.arange(len(V)),gi][:,None]).sum(1)+1
    print(f'{name:28s} R1={np.mean(rank==1):.3f} R5={np.mean(rank<=5):.3f} R10={np.mean(rank<=10):.3f} hit50={np.mean(rank<=50):.3f} hit100={np.mean(rank<=100):.3f} MRR={np.mean(1/rank):.3f}')
    return sc
def enc(t): return np.vstack([S.encode_query(q['query_en'],'en',t) for q in qs])
for t in ['plain','a_photo_of','ensemble','category_adjusted']:
    V=enc(t); sc=ev(V,t)
V=enc('ensemble')
prior=S._clip_category_prior()
for w in [0.2,0.4,0.6,0.8,1.0]:
    A=V-w*prior;A/=np.linalg.norm(A,axis=1,keepdims=True);ev(A,f'prior w={w}')
V=enc('category_adjusted')
sc=V@E.T
for k in [3,5,10]:
  for b in [0.3,0.6,1.0]:
    top=np.argsort(-sc,1)[:,:k]
    R=V+b*E[top].mean(1);R/=np.linalg.norm(R,axis=1,keepdims=True);ev(R,f'PRF k={k} b={b}')
