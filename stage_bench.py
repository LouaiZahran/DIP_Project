import modal
from pathlib import Path
app = modal.App("xl-stage-public-benchmarks")
volume = modal.Volume.from_name("dehaze-training-runs")
image = modal.Image.debian_slim().pip_install("requests")

@app.function(image=image, volumes={"/runs":volume}, timeout=1000)
def stage(url,name):
    import requests, zipfile
    root = Path("/runs/bench")
    root.mkdir(exist_ok=True)
    for name,link in [(name,url),("ohaze.zip","https://www.kaggle.com/api/v1/datasets/download/philiphofmann/o-haze")]:
        if (root/name).exists():
            continue
        with requests.get(link,stream=True,timeout=150) as r:
            print(name,r.status_code,flush=True)
            if r.status_code != 200:
                continue
            with (root/"part").open("wb") as f:
                for chunk in r.iter_content(2**20):
                    f.write(chunk)
        print(name,(root/"part").stat().st_size,flush=True)
        if zipfile.is_zipfile(root/"part"):
            (root/"part").replace(root/name)
            volume.commit()

@app.local_entrypoint()
def main(latest:bool=False):
    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    with api.build_kaggle_client() as c:
        req=ApiListKernelSessionOutputRequest()
        req.user_name="louaizahran"
        req.kernel_slug="dehazexl-mini-train-50-part-2"
        req.page_size=100
        files=c.kernels.kernels_api_client.list_kernel_session_output(req).files
        source="latest.pt" if latest else "epoch-020.pt"
        stage.remote(next(i.url for i in files if i.file_name.endswith(source)), "latest.pt" if latest else "xl20.pt")
