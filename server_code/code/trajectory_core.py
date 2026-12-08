"""Real-only causal feature dynamics and independently calibrated anomaly scores."""
import hashlib
import numpy as np


def gaussian_step(x,sigma=.8):
    import torch
    import torch.nn.functional as F
    a=torch.arange(-2,3,device=x.device,dtype=torch.float32)
    k=torch.exp(-a.square()/(2*sigma*sigma));k=k/k.sum()
    kernel=(k[:,None]*k[None,:])[None,None].expand(3,1,5,5)
    return F.conv2d(F.pad(x.float(),(2,2,2,2),mode='reflect'),kernel,groups=3)


def causal_input(z,t,initial_only=False):
    if initial_only or t==0:return z[:,0]
    return np.concatenate([z[:,0],z[:,t],z[:,t]-z[:,t-1]],axis=1)


def group_split(rows,seed):
    # Every derivative of a source group remains in one partition.
    out={k:[] for k in ['train','validation','distribution','threshold']}
    for i,r in enumerate(rows):
        key=str(seed)+'/'+r['source']+'/'+r['group_id']
        u=int(hashlib.sha256(key.encode()).hexdigest()[:12],16)/16**12
        part='train' if u<.6 else 'validation' if u<.7 else 'distribution' if u<.85 else 'threshold'
        out[part].append(i)
    return {k:np.array(v,dtype=int) for k,v in out.items()}


class RidgeDynamics:
    def __init__(self,alpha=1.,initial_only=False):self.alpha=alpha;self.initial_only=initial_only;self.models=[]
    def fit(self,z):
        from sklearn.linear_model import Ridge
        self.models=[]
        for t in range(4):
            x=causal_input(z,t,self.initial_only).astype('float64');mu=x.mean(0);sd=x.std(0)
            sd=np.maximum(sd,1e-5)
            y=(z[:,t+1]-z[:,t]).astype('float64')
            model=Ridge(alpha=self.alpha,solver='cholesky').fit((x-mu)/sd,y)
            self.models.append((mu,sd,model.coef_,model.intercept_))
        return self
    def errors(self,z):
        values=[]
        for t,(mu,sd,coef,bias) in enumerate(self.models):
            x=causal_input(z,t,self.initial_only).astype('float64')
            pred=((x-mu)/sd)@coef.T+bias
            values.append(np.mean((z[:,t+1]-z[:,t]-pred)**2,axis=1))
        return np.stack(values,1)


class ErrorCDF:
    def fit(self,q):
        if not np.isfinite(q).all():raise ValueError('Non-finite calibration errors')
        self.columns=[np.sort(q[:,j]) for j in range(q.shape[1])];return self
    def score(self,q,two_sided=True):
        result=[]
        for j,v in enumerate(self.columns):
            less=np.searchsorted(v,q[:,j],side='left');leq=np.searchsorted(v,q[:,j],side='right')
            # Midrank smoothing handles ties and avoids zero tail probabilities.
            p=(.5*(less+leq)+.5)/(len(v)+1)
            tail=2*np.minimum(p,1-p) if two_sided else 1-p
            result.append(-np.log(np.clip(tail,1/(2*(len(v)+1)),1)))
        return np.stack(result,1)


def threshold(scores,alpha=.05):
    import math
    k=math.ceil((len(scores)+1)*(1-alpha))
    return float(np.sort(scores)[k-1]) if k<=len(scores) else float('inf')


def simple_errors(z):
    delta=np.diff(z,axis=1)
    previous=np.concatenate([np.zeros_like(delta[:,:1]),delta[:,:-1]],axis=1)
    return dict(single_smoothing=np.mean(delta[:,0]**2,axis=1)[:,None],
        trajectory_magnitude=np.mean(delta**2,axis=2),
        previous_change=np.mean((delta-previous)**2,axis=2),
        endpoint=np.mean((z[:,-1]-z[:,0])**2,axis=1)[:,None])


def metrics(labels,scores,tau):
    from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
    y=np.asarray(labels,dtype=int);pred=scores>tau
    return dict(n=len(y),real=int((y==0).sum()),fake=int((y==1).sum()),
        auroc=float(roc_auc_score(y,scores)),ap=float(average_precision_score(y,scores)),
        bacc=float(balanced_accuracy_score(y,pred)),real_fpr=float(pred[y==0].mean()),
        fake_recall=float(pred[y==1].mean()),threshold=tau)
