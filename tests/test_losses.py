import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from losses import ranking_loss,forward_kl,token_rank

# Active ranking moves the draft up and strongest competing token down.
z=torch.tensor([2.2,2.,0.],requires_grad=True)
loss=ranking_loss(z,1,.1)
assert torch.allclose(loss,torch.tensor(.3))
loss.backward()
assert torch.equal(z.grad,torch.tensor([1.,-1.,0.]))
# A sufficient margin stops the ranking gradient.
z=torch.tensor([2.2,2.4,0.],requires_grad=True)
loss=ranking_loss(z,1,.1);loss.backward()
assert loss.item()==0 and torch.equal(z.grad,torch.zeros(3))
# Preserve the entire distribution, averaging token positions after summing vocab.
reference=torch.tensor([[1.,0.,-1.],[0.,1.,-1.]]).log_softmax(-1)
z=torch.tensor([[.5,.4,-.5],[.4,.5,-.5]],requires_grad=True)
kl=forward_kl(z,reference);kl.backward()
assert kl.item()>0
assert torch.allclose(z.grad,(z.detach().softmax(-1)-reference.exp())/2,atol=1e-7)
assert abs(forward_kl(reference,reference).item())<1e-7
print('PASS: active and stopped margin gradients; exact forward-KL value, direction and token reduction.')

z=torch.tensor([3.,3.,3.,2.])
assert [token_rank(z,i) for i in range(4)]==[1,2,3,4]
print("PASS: token rank uses greedy argmax tie ordering.")
