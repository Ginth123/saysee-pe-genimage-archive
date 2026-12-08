"""Real-only nuisance calibration; never receives class labels or target states."""
import numpy as np
from sklearn.linear_model import Ridge

def nuisance(z,rows):
 # z is physically ordered [z0,..,z4]. Only blurred states enter the conditioner.
 delta=np.diff(z[:,1:],axis=1)
 energy=np.log(np.maximum(np.mean(delta.astype('float64')**2,axis=-1),1e-14))
 dims=np.array([[r['width'],r['height']] for r in rows],dtype=float)
 short=dims.min(1);aspect=np.log(dims.max(1)/np.maximum(short,1))
 up=np.maximum(np.log(448/np.maximum(short,1)),0)
 jpeg=np.array([str(r.get('format','')).upper() in ['JPEG','JPG'] for r in rows],float)
 return np.column_stack([energy,energy**2,up,up**2,aspect,jpeg])

class ConditionalCalibration:
 def fit(self,q,x):
  q=np.asarray(q)
  if q.ndim!=2 or len(q)!=len(x) or not np.isfinite(q).all() or np.any(q<0):raise ValueError('Invalid real-only calibration arrays')
  self.mu=x.mean(0);self.sd=np.maximum(x.std(0),1e-8)
  self.model=Ridge(alpha=10.).fit((x-self.mu)/self.sd,np.log(np.maximum(q,1e-14)))
  residual=self.residual(q,x);self.center=np.median(residual,axis=0)
  self.scale=np.maximum(1.4826*np.median(np.abs(residual-self.center),axis=0),.05)
  return self
 def residual(self,q,x):return np.log(np.maximum(q,1e-14))-self.model.predict((x-self.mu)/self.sd)
 def score(self,q,x):
  # Continuous standardized log-errors retain tail ordering; an explicit
  # alternative to the finite empirical-CDF baseline, not disguised as that baseline.
  return np.mean(np.abs((self.residual(q,x)-self.center)/self.scale),axis=1)
