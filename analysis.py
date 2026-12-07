"""PCA and K-Means of lambda-Ga asymmetry curves, one sample per run.
Run: python analysis.py --data lambda-Ga_forBRIN.zip
"""
import argparse
import io
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from threadpoolctl import threadpool_limits


def read_runs(archive, b, end=8.0):
    """Read measured asymmetry, metadata and uncertainties; ignore fits."""
    rows = []
    pattern = re.compile(rf'lambda-Ga_forBRIN/data_b{b}/\d+(?:p\d+)?K_b{b}$')
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not pattern.fullmatch(name):
                continue
            raw = z.read(name).decode('latin1')
            run = int(re.search(r'Run number\s*:\s*(\d+)', raw)[1])
            temp = float(re.search(r'Temperature\s*:\s*([\d.]+)', raw)[1])
            field = float(re.search(r'Field\s*:\s*([\d.]+)', raw)[1])
            factor = int(re.search(r'bunching factor\s*=\s*(\d+)', raw)[1])
            assert factor == b
            a = np.loadtxt(io.StringIO(raw), comments='!')
            assert a.shape[1] == 4
            rows.append((temp, run, field, a))
    rows.sort(key=lambda r:r[0])
    assert len(rows) == len(set(r[1] for r in rows)) == 21
    # Round time to eliminate export floating-point differences; intersect
    # valid measured times rather than interpolate or fill missing values.
    tables = []
    for _, _, _, a in rows:
        valid = np.isfinite(a[:, :3]).all(axis=1) & (a[:, 2] > 0) & (a[:, 2] < 1000) & (a[:, 0] <= end)
        a = a[valid]
        tables.append(pd.DataFrame({'A':a[:,1], 'error':a[:,2]}, index=np.round(a[:,0],5)))
    common = tables[0].index
    for tab in tables[1:]:
        common = common.intersection(tab.index)
    common = common.sort_values()
    assert len(common) > 0
    X = np.stack([tab.loc[common,'A'].to_numpy() for tab in tables])
    E = np.stack([tab.loc[common,'error'].to_numpy() for tab in tables])
    meta = pd.DataFrame([(r[1],r[0],r[2]) for r in rows],columns=['run','temperature_K','field_G'])
    return meta, common.to_numpy(), X, E


def analyze(archive, b, end=8.0):
    meta, t, X, E = read_runs(archive,b,end)
    # A common inverse-error weight for each time coordinate preserves
    # between-run differences and reduces the influence of noisy late bins.
    # All features have the same physical unit; no per-feature z-scoring.
    weights = 1/np.median(E,axis=0)
    W = X * weights
    pca = PCA(svd_solver='full')
    P = pca.fit_transform(W)
    # Fix the arbitrary sign of PCs using their largest absolute loading.
    for j, v in enumerate(pca.components_):
        if v[np.argmax(np.abs(v))] < 0:
            pca.components_[j] *= -1
            P[:,j] *= -1
    models = {k:KMeans(n_clusters=k,n_init=30,random_state=42).fit(W) for k in range(2,6)}
    scores = {k:silhouette_score(W,m.labels_) for k,m in models.items()}
    best = max(scores,key=scores.get)
    labels = models[best].labels_
    # Use original arbitrary model IDs, not temperature, to define labels.
    meta = meta.assign(PC1=P[:,0], PC2=P[:,1], cluster=labels+1)
    return dict(meta=meta,t=t,X=X,E=E,W=W,pca=pca,P=P,scores=scores,best=best,labels=labels+1,b=b,end=end)


def plots(r, out):
    meta,t,X,pca,P = (r[k] for k in ('meta','t','X','pca','P'))
    T = meta.temperature_K.to_numpy()
    v = pca.explained_variance_ratio_*100
    # Plot style is consistent across the three deliverables.
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    def save(fig, name):
        fig.savefig(out/name,dpi=240,bbox_inches='tight',facecolor='white'); plt.close(fig)
    def axes_labels(ax):
        ax.set_xlabel(f'PC1 ({v[0]:.2f}% variance)'); ax.set_ylabel(f'PC2 ({v[1]:.2f}% variance)')
        ax.grid(alpha=.18); ax.axhline(0,lw=.6,color='0.8'); ax.axvline(0,lw=.6,color='0.8')
    fig,ax=plt.subplots(figsize=(8,5.2),layout='constrained')
    pts=ax.scatter(P[:,0],P[:,1],c=T,cmap='viridis',s=75,edgecolor='0.25',linewidth=.55)
    fig.colorbar(pts,ax=ax,label='Temperature (K)')
    axes_labels(ax); ax.set_title(f'PCA | λ-Ga, b5 (n = {len(T)})',loc='left',fontweight='bold')
    ax.text(.02,.98,f'PC1 + PC2 = {v[:2].sum():.2f}%',transform=ax.transAxes,va='top',fontsize=10)
    save(fig,'01_pca.png')
    fig,ax=plt.subplots(figsize=(8,5.2),layout='constrained')
    for j,c in enumerate(np.unique(r['labels'])):
        mask=r['labels']==c
        ax.scatter(P[mask,0],P[mask,1],s=76,marker=['o','^','s','D','P'][j],label=f'Cluster {c} (n={mask.sum()})',edgecolor='white',linewidth=.7)
    axes_labels(ax); ax.legend(loc='best',frameon=True)
    ax.set_title(f'K-Means | k = {r["best"]}, silhouette = {r["scores"][r["best"]]:.3f}',loc='left',fontweight='bold')
    save(fig,'02_kmeans.png')
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    ks=list(r['scores']); ss=list(r['scores'].values())
    ax.plot(ks,ss,'o-',lw=2); ax.set_xticks(ks); ax.set_ylim(0,max(ss)*1.3)
    for k,s in zip(ks,ss): ax.annotate(f'{s:.3f}',(k,s),xytext=(0,9),textcoords='offset points',ha='center')
    ax.set_xlabel('Number of clusters (k)'); ax.set_ylabel('Silhouette score'); ax.grid(alpha=.2)
    ax.set_title('K-Means model selection | b5',loc='left',fontweight='bold')
    save(fig,'03_silhouette.png')
    fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained')
    for j,c in enumerate(np.unique(r['labels'])):
        m=r['labels']==c
        ax.scatter(T[m],P[m,0],s=70,marker=['o','^','s','D','P'][j],label=f'Cluster {c}')
    ax.set_xlabel('Temperature (K)'); ax.set_ylabel('PC1 score'); ax.grid(alpha=.2); ax.legend()
    ax.set_title('PC1 and cluster membership vs. temperature',loc='left',fontweight='bold')
    save(fig,'04_pc1_temperature.png')
    fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
    for temp in [T.min(),T.max()]:
        i=np.argmin(abs(T-temp)); ax.plot(t,X[i],label=f'{T[i]:g} K',lw=1.5)
    ax.set_xlabel('Time (µs)'); ax.set_ylabel('FB asymmetry (%)'); ax.legend(); ax.grid(alpha=.2)
    ax.set_title('Example measured time series | b5',loc='left',fontweight='bold')
    save(fig,'05_raw_signals.png')
    fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
    idx=np.arange(1,min(10,len(v))+1); ax.bar(idx,v[:len(idx)],label='Individual variance')
    ax.plot(idx,np.cumsum(v[:len(idx)]),'o-',color='C1',label='Cumulative variance')
    ax.set_xticks(idx); ax.set_ylim(0,100); ax.set_ylabel('Explained variance (%)'); ax.set_xlabel('Principal component'); ax.legend(); ax.grid(axis='y',alpha=.2)
    ax.set_title('PCA explained variance | b5',loc='left',fontweight='bold'); save(fig,'06_scree.png')


def main(data, output):
    output=Path(output); out=output/'plots'; res=output/'results'; out.mkdir(parents=True,exist_ok=True); res.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        runs={b:analyze(data,b) for b in (1,3,5)}
        r=runs[5]; plots(r,out)
        summary=[]
        for b,a in runs.items():
            a['meta'].to_csv(res/f'run_scores_b{b}.csv',index=False)
            v=a['pca'].explained_variance_ratio_*100
            summary.append({'binning':b,'samples':len(a['meta']),'features':len(a['t']),'time_start_us':a['t'][0],'time_end_us':a['t'][-1], 'PC1_pct':v[0],'PC2_pct':v[1],'PC1_PC2_pct':v[:2].sum(),'best_k':a['best'],'silhouette':a['scores'][a['best']], 'ARI_vs_b5':adjusted_rand_score(r['meta'].sort_values('run').cluster,a['meta'].sort_values('run').cluster)})
        pd.DataFrame(summary).to_csv(res/'binning_comparison.csv',index=False)
        pd.DataFrame({'k':list(r['scores']),'silhouette':list(r['scores'].values())}).to_csv(res/'silhouette_b5.csv',index=False)
        sens=[]
        for end in (6.,8.,10.,12.):
            for b in (1,3,5):
                a=analyze(data,b,end)
                sens.append(dict(binning=b,time_max_us=end,k=a['best'],silhouette=a['scores'][a['best']],ARI_vs_b5_8us=adjusted_rand_score(r['meta'].sort_values('run').cluster,a['meta'].sort_values('run').cluster)))
        pd.DataFrame(sens).to_csv(res/'window_sensitivity.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(r['meta'].to_string(index=False))
    print('Silhouette:',r['scores'])
    return r


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('lambda-Ga_forBRIN.zip'))
    parser.add_argument('--output',type=Path,default=Path('.'))
    args=parser.parse_args()
    main(args.data,args.output)
