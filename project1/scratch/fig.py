import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
cfg=['CLIP-only','CLIP-heavy','Balanced','BLIP-heavy','BLIP-only']
r1_old=[.20,.30,.30,.40,.50]; r1_new=[.20,.30,.30,.50,.70]
r5_old=[.30,.30,.50,.60,.60]; r5_new=[.30,.30,.60,.80,.80]
mrr_new=[.2714,.3468,.4031,.6053,.7559]
fig,ax=plt.subplots(1,2,figsize=(10,3.8),dpi=200)
x=np.arange(5);w=.38
for a,(o,n,t) in zip(ax,[(r1_old,r1_new,'Recall@1'),(r5_old,r5_new,'Recall@5')]):
    b1=a.bar(x-w/2,o,w,label='Ensemble',color='#9aa7b8')
    b2=a.bar(x+w/2,n,w,label='Category-adjusted',color='#1f6fb2')
    for b in list(b1)+list(b2):
        a.text(b.get_x()+b.get_width()/2,b.get_height()+.01,f'{b.get_height():.2f}',ha='center',fontsize=7)
    a.set_xticks(x);a.set_xticklabels(cfg,fontsize=8,rotation=15)
    a.set_ylim(0,1);a.set_title(t+' (N = 50, 10 caption)',fontsize=10);a.grid(axis='y',alpha=.3)
ax[0].legend(fontsize=8,loc='upper left')
plt.tight_layout()
plt.savefig(r'c:\CDCNTT\BTL\project1\outputs\figure_weights_old_vs_new.png')
