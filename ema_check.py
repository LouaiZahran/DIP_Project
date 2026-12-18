"""Short paired EMA check from the last Kaggle checkpoint."""
import modal
import json
from pathlib import Path
from modal_train import training_image, training_volume, data_cache

app=modal.App("xl-resume-ema")

@app.function(image=training_image.add_local_python_source("modal_train"),gpu="A100-80GB",
              volumes={"/runs":training_volume,"/cache":data_cache},cpu=2,memory=16384,timeout=1450,
              scaledown_window=2)
def resume():
    import torch
    import math
    import copy
    from time import monotonic
    from torch.utils.tensorboard import SummaryWriter
    from modal_train import build_training_model, TILE_ROOT, make_loader, train_step, on_gpu, evaluate
    start=monotonic()
    torch.manual_seed(22)
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    model,opt,loss,_=build_training_model("dehazexl-upstream",3e-5)
    root=Path("/runs/bench")
    state=torch.load(root/"latest.pt",weights_only=True,map_location="cpu",mmap=True)
    scenes=json.loads((TILE_ROOT/"manifest.json").read_text())["scenes"]
    assert scenes==state["settings"]["scenes"] and state["epoch"]==23 and state["seen"]==444
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    opt.param_groups[0]["foreach"]=False
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"][0])
    del state
    out=root/"ema23"
    out.mkdir(exist_ok=True)
    writer=SummaryWriter(str(out/"events"))
    batches=make_loader(scenes["train"],45,111)
    model.train()
    for i,batch in enumerate(batches,1):
        lr=1e-6+0.5*(3e-5-1e-6)*(1+math.cos(math.pi*(i-1)/(len(batches)-1)))
        opt.param_groups[0]["lr"]=lr
        total=train_step(opt,loss,*on_gpu(batch),4)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),0.001)
        writer.add_scalar("train/l1",total[1].item(),i+21231)
        if i%100==0 or i==1:
            print(i,len(batches),lr,total[1].item(),monotonic()-start,flush=True)
    report={}
    for label,net in [("raw",model),("ema",ema)]:
        torch.save(net.state_dict(),out/(label+".pt"))
        report[label]=evaluate(net,scenes["validation"],4,writer,"validation-"+label,23)[0]
        print(label,report[label],flush=True)
        training_volume.commit()
    selected=max(report,key=lambda k:report[k]["psnr"])
    report["selected"]=selected
    report["test"]=evaluate(ema if selected=="ema" else model,scenes["test"],4,writer,"test",23)[0]
    writer.close()
    report["seconds"]=monotonic()-start
    (out/"evaluation.json").write_text(json.dumps(report,indent=2))
    training_volume.commit()
    return report

@app.local_entrypoint()
def main():
    report=resume.remote()
    Path("artifacts/native/ema23.json").write_text(json.dumps(report,indent=2))
    print(report)
