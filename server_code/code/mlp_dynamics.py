"""The Word's two-layer predictor, trained only on frozen real-image features."""
import copy,os
import numpy as np
import torch
from torch import nn

def inputs(z):
    n,_,d=z.shape;out=[]
    for t in range(4):
        previous=z[:,t]-z[:,t-1] if t else np.zeros_like(z[:,0])
        stage=np.zeros((n,4),dtype='float32');stage[:,t]=1
        out.append(np.concatenate([z[:,0],z[:,t],previous,stage],axis=1))
    return np.stack(out,1)

class MLPDynamics:
    def __init__(self,seed,learning_rate=.001):self.seed=seed;self.learning_rate=learning_rate
    def fit(self,train,validation):
        # Each trial starts from identical seeded initialization. Choose only by
        # held-out REAL prediction MSE; generated labels/scores never enter.
        trials=[];best=None;best_loss=float('inf')
        for lr in [.0003,.001]:
            candidate=MLPDynamics(self.seed,lr)._fit_one(train,validation)
            loss=float(candidate.errors(validation).mean())
            trials.append(dict(learning_rate=lr,real_validation_mse=loss,best_epoch=candidate.best_epoch,history=candidate.history))
            if loss<best_loss:best_loss=loss;best=candidate
        self.__dict__.update(best.__dict__);self.training_trials=trials
        return self
    def _fit_one(self,train,validation):
        torch.set_num_threads(2)
        use_cuda=os.environ.get('SAYSEE_TRAIN_DEVICE')=='cuda'
        self.training_device='cuda_fp32_no_tf32' if use_cuda else 'cpu_fp32'
        if use_cuda:
            import resource_guard
            if not torch.cuda.is_initialized():
                if resource_guard.idle_reason() is not None:raise resource_guard.ResourceConflict('GPU became busy before predictor allocation')
            else:resource_guard.ensure_exclusive_during_inference()
        torch.manual_seed(self.seed)
        x=inputs(train).reshape(-1,train.shape[-1]*3+4)
        y=np.diff(train,axis=1).reshape(-1,train.shape[-1])
        self.mu=x.mean(0);self.sd=np.maximum(x.std(0),1e-5)
        self.ymu=y.mean(0);self.scale=max(float(y.std()),1e-5)
        tx=torch.from_numpy(((x-self.mu)/self.sd).astype('float32'))
        ty=torch.from_numpy(((y-self.ymu)/self.scale).astype('float32'))
        vx=torch.from_numpy(((inputs(validation).reshape(-1,x.shape[1])-self.mu)/self.sd).astype('float32'))
        vy=torch.from_numpy(((np.diff(validation,axis=1).reshape(-1,y.shape[1])-self.ymu)/self.scale).astype('float32'))
        self.net=nn.Sequential(nn.Linear(x.shape[1],256),nn.GELU(),nn.Linear(256,y.shape[1]))
        device=torch.device('cuda' if use_cuda else 'cpu')
        self.net.to(device);tx=tx.to(device);ty=ty.to(device);vx=vx.to(device);vy=vy.to(device)
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=self.learning_rate,weight_decay=.0001)
        best=float('inf');best_state=None;stale=0;self.history=[]
        rng=torch.Generator().manual_seed(self.seed)
        for epoch in range(200):
            if use_cuda and epoch%5==0:resource_guard.ensure_exclusive_during_inference()
            self.net.train();order=torch.randperm(len(tx),generator=rng)
            for pos in range(0,len(tx),512):
                idx=order[pos:pos+512];optimizer.zero_grad(set_to_none=True)
                loss=(self.net(tx[idx])-ty[idx]).square().mean();loss.backward();optimizer.step()
            self.net.eval()
            with torch.inference_mode():loss=float((self.net(vx)-vy).square().mean())
            self.history.append(dict(epoch=epoch+1,real_validation_mse=loss*self.scale**2))
            if loss<best:
                best=loss;best_state=copy.deepcopy(self.net.state_dict());self.best_epoch=epoch+1;stale=0
            else:stale+=1
            if epoch%10==0:print('REAL_ONLY_MLP_FP32',self.seed,self.learning_rate,epoch+1,loss*self.scale**2,flush=True)
            if stale>=30:break
        self.net.load_state_dict(best_state);self.net.cpu();self.net.eval();self.net.requires_grad_(False)
        return self
    def errors(self,z):
        x=inputs(z).reshape(-1,z.shape[-1]*3+4)
        with torch.inference_mode():pred=self.net(torch.from_numpy(((x-self.mu)/self.sd).astype('float32'))).numpy()
        pred=(pred*self.scale+self.ymu).reshape(len(z),4,z.shape[-1])
        return np.mean((np.diff(z,axis=1)-pred)**2,axis=2)
