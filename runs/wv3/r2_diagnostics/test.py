from pan_pipeline import initialize,build_model
import importlib,torch,sys
initialize(123,torch.device("cuda:0"))
old,new=sys.argv[1:3]
mod=importlib.import_module('models.tide_orbit8_'+new)
a=build_model('tide_orbit8_'+old).cuda()
state=torch.get_rng_state()
torch.manual_seed(123)
b=mod.build().cuda()
print('same rng',state.equal(torch.get_rng_state()))
print('params',sum(p.numel() for p in b.parameters()))
diff=[n for n,p in b.named_parameters() if n not in a.state_dict() or not p.equal(a.state_dict()[n])]
print('diff',diff)
with torch.no_grad():
    for h,w in [(16,24),(128,128)]:
        args=[torch.rand(1,c,y,x,device="cuda:0") for c,y,x in [(4,h,w),(4,h*4,w*4),(1,h*4,w*4)]]
        y=b(*args)
        print(y.shape,y.isfinite().all().item(),(y-a(*args)).abs().max().item())
        assert y.shape==args[1].shape and y.isfinite().all()
args=[torch.rand(2,c,h,h,device='cuda:0') for c,h in [(4,32),(4,128),(1,128)]]
loss=mod.training_loss(b(*args),torch.rand_like(args[1]))
loss.backward()
print('norm',torch.nn.utils.clip_grad_norm_(b.parameters(),1.,error_if_nonfinite=True))
for n,p in b.named_parameters():
    if n in diff:
        print(n,p.shape,p.grad.abs().max().item(),p.grad.count_nonzero().item())
