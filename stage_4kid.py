from pathlib import Path
import modal
app = modal.App("xl-4kid")
vol = modal.Volume.from_name("dehaze-training-runs")
img = modal.Image.debian_slim().pip_install("requests","pillow")

@app.function(image=img, volumes={"/runs":vol},cpu=2,memory=4096,timeout=5400)
def stage():
    import requests,tarfile,shutil,subprocess,time
    from concurrent.futures import ThreadPoolExecutor
    root=Path("/runs/bench/4kid")
    root.mkdir(exist_ok=True)
    print(shutil.disk_usage("/tmp"),flush=True)
    def get(i):
        name="4kID.tar.gz.part-a"+chr(97+i)
        size=4194304000 if i<12 else 775873639
        dest=Path("/tmp")/name
        for attempt in range(6):
            try:
                start=dest.stat().st_size if dest.exists() else 0
                if start==size:
                    return dest
                with requests.get("https://huggingface.co/datasets/AaronCIH/PIR_tar/resolve/main/Dehaze/"+name,headers={"Range":f"bytes={start}-"},stream=True,timeout=120) as r:
                    print(i,r.status_code,start,flush=True)
                    if r.status_code not in (200,206):
                        time.sleep(5)
                        continue
                    with dest.open("ab" if r.status_code==206 else "wb") as f:
                        for chunk in r.iter_content(2**20):
                            f.write(chunk)
                if dest.stat().st_size==size:
                    print("ready",i,flush=True)
                    return dest
            except Exception as e:
                print(type(e),flush=True)
        raise RuntimeError(name)
    with ThreadPoolExecutor(5) as pool:
        downloads=[pool.submit(get,i) for i in range(13)]
        class Stream:
            index=0
            f=None
            def read(self,n):
                while self.index<13:
                    if self.f is None:
                        self.f=downloads[self.index].result().open("rb")
                    data=self.f.read(n)
                    if data:
                        return data
                    self.f.close()
                    self.f=None
                    self.index+=1
                return b""
        with tarfile.open(fileobj=Stream(),mode="r|*",bufsize=2**20) as tar:
            names=[]
            for item in tar:
                if not item.isfile() or ".." in item.name or item.name.startswith("/"):
                    continue
                if len(names)<8 or len(names)%1000==0:
                    print(len(names),item.name,item.size,flush=True)
                names.append(item.name)
                out=root/item.name
                out.parent.mkdir(parents=True,exist_ok=True)
                if not out.exists():
                    with out.open("wb") as f:
                        shutil.copyfileobj(tar.extractfile(item),f,2**20)
                if len(names)%2000==0:
                    vol.commit()
            (root/"index.txt").write_text("\n".join(names))
            vol.commit()
            print("complete",len(names))
