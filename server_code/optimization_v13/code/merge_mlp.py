"""A constant weighted sum of compatible two-layer GELUs is one wider MLP."""
import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
from normalized_mlp import NormalizedMLP

def fit_and_merge(models,validation,denominator,seed):
 base=models[0]
 for m in models:
  for key in ['mu','sd','ymu','scale']:np.testing.assert_array_equal(getattr(m,key),getattr(base,key))
 e=np.stack([m.residuals(validation) for m in models]);flat=(e.astype('float64')/np.sqrt(denominator)[None,None,:,None]).reshape(len(models),-1);gram=flat@flat.T/flat.shape[1]
 initial=np.zeros(len(models));initial[int(np.argmin(np.diag(gram)))]=1
 opt=minimize(lambda w:float(w@gram@w),initial,jac=lambda w:2*gram@w,bounds=[(0,1)]*len(models),constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],method='SLSQP',options=dict(ftol=1e-12,maxiter=2000))
 weights=np.maximum(opt.x,0) if opt.success else initial;weights[weights<1e-7]=0;weights/=weights.sum()
 if weights@gram@weights>initial@gram@initial+1e-8:weights=initial
 layers=[[x for x in m.net if isinstance(x,nn.Linear)] for m in models]
 if any(len(a)!=2 for a in layers):raise ValueError('Only original two-affine-layer predictors can be merged')
 active=[i for i,w in enumerate(weights) if w>0];width=sum(layers[i][0].out_features for i in active)
 merged=NormalizedMLP(dict(name='real_validation_merged_two_layer',width=width,mode='stage'),seed)
 for key in ['mu','sd','ymu','scale']:setattr(merged,key,getattr(base,key).copy())
 merged.net=nn.Sequential(nn.Linear(layers[0][0].in_features,width),nn.GELU(),nn.Linear(width,layers[0][1].out_features))
 with torch.no_grad():
  merged.net[2].bias.zero_();start=0
  for i in active:
   first,last=layers[i];stop=start+first.out_features;merged.net[0].weight[start:stop].copy_(first.weight);merged.net[0].bias[start:stop].copy_(first.bias)
   merged.net[2].weight[:,start:stop].copy_(last.weight*float(weights[i]));merged.net[2].bias.add_(last.bias,alpha=float(weights[i]));start=stop
 merged.net.eval().requires_grad_(False);expected=np.sum(e*weights[:,None,None,None],axis=0);actual=merged.residuals(validation)
 relative=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected),1e-12));score=float((np.mean(actual**2,axis=2)/denominator).mean())
 if relative>1e-4 or score>float(np.diag(gram).min())+1e-6:raise ValueError('Merged predictor equivalence or real validation check failed')
 audit=dict(weights=weights.tolist(),optimizer_success=bool(opt.success),optimizer_message=str(opt.message),best_single_real_validation_score=float(np.diag(gram).min()),merged_real_validation_score=score,merged_width=width,merged_affine_layers=2,weighted_residual_relative_difference=relative,constant_weights_all_images_and_stages=True)
 return merged,audit
