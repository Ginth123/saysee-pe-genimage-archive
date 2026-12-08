"""Real-only joint calibration of the same four prediction errors."""
import numpy as np
from sklearn.covariance import LedoitWolf
class JointCalibration:
 def fit(self,q,x,conditional):
  self.conditional=conditional;u=self.standardize(q,x)
  if u.ndim!=2 or u.shape[1]!=4 or not np.isfinite(u).all():raise ValueError('Expected finite4-stage real residuals')
  self.covariance=LedoitWolf().fit(u);self.location=self.covariance.location_.copy();self.precision=self.covariance.precision_.copy();return self
 def standardize(self,q,x):
  c=self.conditional;return (c.residual(q,x)-c.center)/c.scale
 def scores(self,q,x):
  u=self.standardize(q,x);v=u-self.location
  return dict(absolute_mean=np.abs(u).mean(1),joint=np.sqrt(np.maximum(np.einsum('ni,ij,nj->n',v,self.precision,v)/4,0)),diagonal_rms=np.sqrt(np.mean(u*u,1)),maximum=np.max(np.abs(u),1))
