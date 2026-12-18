from native_eval import app, image, training_volume, data_cache, root, build_training_model
import sys
import json
from pathlib import Path
from time import monotonic


@app.function(image=image.add_local_python_source("native_eval"),gpu="A100-80GB",cpu=4,memory=16384,timeout=1200,
              volumes={"/runs":training_volume,"/cache":data_cache},scaledown_window=2)
def pilot():
    import torch
    from torch.nn import functional as F
    from torch.utils.tensorboard import SummaryWriter
    from modal_train import make_loader, TILE_ROOT, psnr_ssim
    sys.path.insert(0,"/root/refine")
    from calibrate import Calibrator
    from itertools import islice
    start=monotonic()
    torch.manual_seed(22)
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    scenes=json.loads((TILE_ROOT/"manifest.json").read_text())["scenes"]
    model=build_training_model("dehazexl-upstream",1e-4)[0].eval()
    model.load_state_dict(torch.load(root/"xl20.pt",weights_only=True,map_location="cpu"))
    folder=root/"physics"
    folder.mkdir(exist_ok=True)
    writer=SummaryWriter(str(folder/"events"))
    data={}
    with torch.no_grad():
        for split,n in [("train",256),("validation",128),("test",192)]:
            data[split]=[]
            loader=make_loader(scenes[split],23 if split=="train" else None)
            for i,batch in enumerate(islice(loader,n)):
                h,gt=[x.cuda() for x in batch[:2]]
                pred=model(h.float()/255).clamp_(0,1).mul_(255).round_().byte()
                data[split].append((h,gt,pred))
                if i%64==0:
                    print(split,i,round(monotonic()-start),flush=True)
    del model
    torch.cuda.empty_cache()
    modes=["control","residual","physical","reliability"]
    torch.manual_seed(22)
    initial=Calibrator("control").state_dict()
    nets={}
    optim={}
    for name in modes:
        net=Calibrator("control" if name=="control" else "haze").cuda()
        net.load_state_dict(initial)
        nets[name]=net
        optim[name]=torch.optim.AdamW(net.parameters(),lr=0.001,weight_decay=0.0001)
    def target(h,y):
        def pool(x):
            return F.avg_pool2d(x.mean(1,keepdim=True),32).flatten(2).transpose(1,2)
        # Estimate airlight from the brightest 0.1% of pooled dark-channel pixels.
        rgb=F.avg_pool2d(h,8).flatten(2)
        idx=rgb.amin(1).topk(16,1).indices[:,None].expand(-1,3,-1)
        air=rgb.gather(2,idx).mean(2)[:,:,None,None]
        energy=pool((y-air).square())
        transmission=(pool((h-air)*(y-air))/(energy+1e-6)).clamp(0,1)
        return (pool((h-y).abs())/0.25).clamp_max(1),1-transmission,energy/(energy+0.005)

    def run(name,h,b,disable=False):
        net=nets[name]
        if name!="reliability" or disable:
            return net(h,b,disable)
        # Steer toward clear, textured source tokens using an observed contrast prior.
        gray=h.mean(1,keepdim=True)
        contrast=(F.avg_pool2d(gray.square(),32)-F.avg_pool2d(gray,32).square()).clamp_min(0).sqrt()
        confidence=(contrast/(contrast+0.035)).flatten(2).transpose(1,2)
        net.reliability=confidence
        return net(h,b)
    history={key:[] for key in modes}
    best={key:-1 for key in modes}
    for epoch in range(1,4):
        for j in torch.randperm(256,generator=torch.Generator().manual_seed(epoch+22)):
            h,y,b=[x.float()/255 for x in data["train"][j]]
            residual,physical,conf=target(h,y)
            for name in modes:
                opt=optim[name]
                opt.zero_grad(set_to_none=True)
                pred,s=run(name,h,b)
                loss=F.l1_loss(pred,y)+2*F.mse_loss(pred,y)
                if name=="residual":
                    loss=loss+0.01*F.l1_loss(s,residual)
                if name in ("physical","reliability"):
                    loss=loss+0.01*((s-physical).abs()*conf).sum()/conf.sum().clamp_min(1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(nets[name].parameters(),1,error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            for name in modes:
                vals=[]
                for batch in data["validation"]:
                    h,y,b=[x.float()/255 for x in batch]
                    p=run(name,h,b)[0].clamp(0,1).mul(255).round()/255
                    vals.append(-10*(p-y).square().mean((1,2,3)).log10())
                val=torch.cat(vals).mean().item()
                history[name].append(val)
                writer.add_scalar("validation/"+name,val,epoch)
                if val>best[name]:
                    best[name]=val
                    torch.save(nets[name].state_dict(),folder/(name+".pt"))
        writer.flush()
        training_volume.commit()
        print(epoch,history,monotonic()-start,flush=True)
    tests={}
    with torch.no_grad():
        for name in ["base",*modes]:
            if name!="base":
                nets[name].load_state_dict(torch.load(folder/(name+".pt"),weights_only=True))
            for disable in ([False,True] if name in modes[1:] else [False]):
                values=[]
                for batch in data["test"]:
                    h,y,b=[x.float()/255 for x in batch]
                    p=b if name=="base" else run(name,h,b,disable)[0]
                    values.append(psnr_ssim(p,y))
                tests[name+("-disabled" if disable else "")]=torch.cat(values).double().mean(0).tolist()
    writer.close()
    result=dict(history=history,test=tests,seconds=monotonic()-start)
    (folder/"report.json").write_text(json.dumps(result,indent=2))
    training_volume.commit()
    return result


@app.local_entrypoint()
def physics():
    result=pilot.remote()
    print(result)
    Path("artifacts/native/physics.json").write_text(json.dumps(result,indent=2))
