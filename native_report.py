"""Build native-resolution tables and aligned zoom figures from Modal records."""
import csv
import io
import json
import zipfile
from pathlib import Path
from statistics import mean
import fitz
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

root = Path("artifacts/native")
out = root/"presentation"
out.mkdir(exist_ok=True)
for font,file in [("Body","segoeui"), ("Bold","segoeuib")]:
    pdfmetrics.registerFont(TTFont(font,f"C:/Windows/Fonts/{file}.ttf"))
names = {"mini":"8KDehaze-mini", "ohaze":"O-HAZE", "4kid":"4KID"}
methods = {"base":"DehazeXL", "uniform":"Uniform fusion", "fusion":"Boundary fusion",
           "calibration":"Haze calibration", "combined":"Fusion + calibration"}
data = {key:[json.loads(path.read_text()) for path in sorted((root/key).glob("*.json"))] for key in names}
ink, slate, teal, orange = "#10243A","#405970","#007269","#D54D1C"
pdf = Canvas(str(out/"DehazeXL.pdf"), pagesize=(1440,810))
pdf.setTitle("DehazeXL  /  Native-resolution results")
pages = []


def text(x,y,value,size=18,color=ink,bold=False,center=False):
    pdf.setFillColor(color)
    pdf.setFont("Bold" if bold else "Body",size)
    (pdf.drawCentredString if center else pdf.drawString)(x,810-y,str(value))


def rect(x,y,w,h,color):
    pdf.setFillColor(color)
    pdf.rect(x,810-y-h,w,h,fill=1,stroke=0)


def heading(section,title,sub):
    rect(0,0,1440,810,"#FAFBFC")
    rect(0,0,1440,8,teal)
    text(42,47,section.upper(),16,teal,True)
    text(42,94,title,35,ink,True)
    text(42,128,sub,18,slate)


def finish(label):
    pages.append(label)
    pdf.showPage()


def stats(rows):
    return {k:{v:mean(r["metrics"][k][v] for r in rows)
               for v in ("psnr","ssim","original","shifted","union")} for k in methods}


def overview():
    heading("DehazeXL    /    Native-resolution results", "How well does the combined model transfer?",
            "Two offset passes with boundary weighting, followed by haze-aware residual calibration")
    for i,(key,n) in enumerate([("mini",12),("ohaze",45),("4kid",500)]):
        rows=data[key]
        assert len(rows)==n and len({r["files"][0] for r in rows})==n
        scores=stats(rows)
        base,combined=scores["base"],scores["combined"]
        delta=combined["psnr"]-base["psnr"]
        wins=sum(r["metrics"]["combined"]["psnr"]>r["metrics"]["base"]["psnr"] for r in rows)
        x=44+459*i
        rect(x,182,430,374,"#EAF0F4")
        text(x+24,227,names[key],24,ink,True)
        text(x+24,265,f"{n} paired images",18,slate)
        text(x+24,338,f"{delta:+.3f} dB",44,teal,True)
        text(x+24,382,f"PSNR    {base['psnr']:.3f} → {combined['psnr']:.3f}",20)
        text(x+24,420,f"SSIM    {base['ssim']:.5f} → {combined['ssim']:.5f}",20)
        text(x+24,458,f"Seam error reduced by {100*(1-combined['union']/base['union']):.1f}%",19)
        text(x+24,518,f"PSNR improved on {wins} of {n} pairs",18,ink,True)
    text(44,618,"Evaluation protocol",22,ink,True)
    text(44,659,"The same epoch-20 model trained on 15 aerial scenes was evaluated on all three sets without external fine-tuning.",19,slate)
    text(44,698,"PSNR and SSIM average whole-image RGB results. Seam error covers both the original and the offset grids.",19,slate)
    text(44,737,"The 12 aerial pairs share three scenes. The 500 daytime video frames can include nearby views.",19,slate)
    finish("overview")


def table(key,rows,label):
    scores=stats(rows)
    heading("Native-resolution evaluation     /     "+label, f"{names[key]}   /   {len(rows)} paired images",
            "8KDehaze-mini training • Kaggle epoch 20 • Mean per-image RGB metrics at the original resolution")
    xs=[405,570,731,892,1068,1243]
    rect(42,174,1356,54,ink)
    text(62,209,"Method",19,"#FFFFFF",True)
    for x,h in zip(xs,["PSNR ↑","SSIM ↑","Δ PSNR","Original ↓","Shifted ↓","Union ↓"]):
        text(x,209,h,18,"#FFFFFF",True,True)
    for i,(name,d) in enumerate(scores.items()):
        y=228+i*70
        if i%2==0:
            rect(42,y,1356,70,"#EAF0F4")
        text(62,y+44,methods[name],21,ink,True)
        delta=d["psnr"]-scores["base"]["psnr"]
        values=[f"{d['psnr']:.3f}",f"{d['ssim']:.5f}",f"{delta:+.3f}" if i else "—",
                *[f"{1000*d[m]:.3f}" for m in ("original","shifted","union")]]
        for x,v,m in zip(xs,values,("psnr","ssim",None,"original","shifted","union")):
            best=m and d[m]==(max if m in ("psnr","ssim") else min)(a[m] for a in scores.values())
            text(x,y+44,v,21,teal if best else ink,bool(best),True)
    text(43,632,"How to read the seam metrics",20,ink,True)
    text(43,668,"Each value is 1,000 × mean absolute RGB gradient error across patch edges. Lower is better.",18,slate)
    text(43,698,"The second pass shifts the 256 px grid by 128 px on both axes. Union includes both sets of edges.",18,slate)
    text(43,756,"All methods use the same frozen backbone. External sets measure transfer to unseen domains.",17,teal,True)
    finish(key+"-"+str(len(rows))+"-metrics")
    return scores


def figure(key,row):
    path=root/key/f"{row['index']:03}.zip"
    cx,cy=row["center"]
    w,h=row["width"],row["height"]
    file=Path(row["files"][0])
    title=file.stem if key!="mini" else file.stem+"   /   "+file.parent.name
    heading(names[key]+f"     /     {w} × {h}",title,
            f"Same 256 × 256 region in every column • Center ({cx}, {cy}) • Orange ticks mark the original vertical patch edge")
    with zipfile.ZipFile(path) as z:
        for i,k in enumerate(["hazy","gt","base","fusion","calibration","combined"]):
            x=36+i*230
            name=dict(hazy="Hazy input",gt="Ground truth",**methods)[k]
            text(x+109,173,name,18,teal if i>2 else ink,True,True)
            image=ImageReader(io.BytesIO(z.read(k+"-frame.jpg")))
            scale=min(218/w,184/h)
            left=x+(218-w*scale)/2
            top=194+(184-h*scale)/2
            pdf.drawImage(image,left,810-top-h*scale,w*scale,h*scale)
            for color,size in [("#FFFFFF",3.6),(orange,1.8)]:
                pdf.setLineWidth(size)
                pdf.setStrokeColor(color)
                pdf.rect(left+(cx-128)*scale,810-top-(cy+128)*scale,256*scale,256*scale,fill=0)
            image=ImageReader(io.BytesIO(z.read(k+"-detail.png")))
            pdf.drawImage(image,x,176,218,218)
            for ty in (401,635):
                rect(x+107,ty,4,14,orange)
            if i>=2:
                m=row["metrics"][k]
                text(x+109,685,f"{m['psnr']:.2f} dB  /  {m['ssim']:.4f}",17,ink,True,True)
    text(36,685,"Whole-image PSNR / SSIM",17,slate,True)
    text(36,745,"Crop selection uses the largest average baseline gradient error along a 192 px vertical seam segment.",17,slate)
    text(36,775,"The selection highlights difficult boundaries. All images contribute equally to the quantitative tables.",16,slate)
    finish(key+f"-{row['index']:03}")


def boundary_slide():
    heading("Controlled comparison    /    Spatial fusion",
            "Boundary weighting reduced seam error on all 557 pairs",
            "Both methods reuse the same two forward passes. Only the rule for combining pixels changes.")
    text(45,200,"Mean gradient error across both grids  × 1,000",21,ink,True)
    rect(790,181,22,22,"#8499B3")
    text(824,200,"Equal weights",18)
    rect(1040,181,22,22,teal)
    text(1074,200,"Boundary weights",18)
    for i,key in enumerate(("mini","ohaze","4kid")):
        summary=stats(data[key])
        x,y=266,244+i*126
        text(45,y+43,names[key],21,ink,True)
        for offset,method,color in [(0,"uniform","#8499B3"),(39,"fusion",teal)]:
            value=summary[method]["union"]*1000
            rect(x,y+offset,25*value,30,color)
            text(x+25*value+12,y+offset+23,f"{value:.2f}",18)
        gain=1-summary["fusion"]["union"]/summary["uniform"]["union"]
        text(1240,y+43,f"−{gain:.1%}",26,teal,True,True)
    text(45,655,"Why measure both grids?",22,ink,True)
    text(45,693,"Shifting the patch layout improves the original seams and introduces smaller errors on the offset grid.",19,slate)
    text(45,729,"We compare predicted and true RGB changes across both sets of boundaries, weighted by the number of samples.",18,slate)
    text(45,769,"The metric covers the two 256 px grids. It does not measure every possible artifact.",17,slate)
    finish("seam-control")


def method_slide():
    heading("Method    /    Full-image transfer", "From one prediction to two complementary views",
            "Frozen DehazeXL trained on 8KDehaze-mini • Epoch 20 • 256 px internal patch size")
    for i,(title,items) in enumerate([
        ("Original pass",["Process the whole image with global attention.","Replicate edges to a square multiple of 256.","Crop the result back to its original size."]),
        ("Shifted pass",["Pad the top and left by 128 pixels.","Process the image again, then align the output.","This moves patch edges into patch interiors."]),
        ("Boundary weighting",["Give each axis a weight of 0.1 at a patch edge.","Increase linearly to 1 over the next 32 pixels.","Multiply the axis weights and normalize across views."]),
        ("Residual calibration",["Estimate a local RGB shift and residual gain.","Use the hazy image and fused prediction as inputs.","Apply the learned correction in 1024 px windows."])]):
        x=42+(i%2)*690
        y=174+(i//2)*235
        rect(x,y,663,210,"#EAF0F4")
        text(x+25,y+47,title,24,teal,True)
        for j,line in enumerate(items):
            text(x+25,y+93+j*36,line,19,ink)
    text(42,683,"Evaluation uses uint8 RGB predictions, a 7 × 7 SSIM window and mean per-image scores.",19,ink,True)
    text(42,725,"O-HAZE and 4KID use new seed-22 samples. DehazeXL’s authors trained on each target dataset.",18,slate)
    text(42,759,"Our evaluation measures generalization from the aerial training set to outdoor photographs and street video.",18,slate)
    finish("method")


overview()
boundary_slide()
method_slide()
summary={}
raw=[]
for key,rows in data.items():
    if key=="ohaze":
        summary["ohaze5"]=table(key,rows[:5],"Seed 22 sample")
    summary[key]=table(key,rows,"Held-out scenes" if key=="mini" else "Cross-dataset transfer")
    for row in rows:
        for method,metrics in row["metrics"].items():
            raw.append(dict(dataset=key,index=row["index"],hazy=row["files"][0],gt=row["files"][1],
                            width=row["width"],height=row["height"],method=method,**metrics))
for i in range(12):
    for key in data:
        if "center" in data[key][i]:
            figure(key,data[key][i])
pdf.save()
(out/"summary.json").write_text(json.dumps(summary,indent=2))
with (out/"per-image.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=raw[0].keys())
    writer.writeheader()
    writer.writerows(raw)
with fitz.open(out/"DehazeXL.pdf") as doc:
    for page,label in zip(doc,pages,strict=True):
        page.get_pixmap(matrix=fitz.Matrix(2,2)).save(out/(label+".png"))
        if label in ("method","seam-control","overview","mini-001","mini-12-metrics","ohaze-000","4kid-000"):
            page.get_pixmap(matrix=fitz.Matrix(.65,.65)).save(root/(label+".png"))
for k,v in summary.items():
    print(k,[(method, round(m["psnr"],3),round(m["ssim"],5),round(m["union"]*1000,3)) for method,m in v.items()])


# Retain vector tables and compress only the three example pages in the short handout.
with fitz.open(out/"DehazeXL.pdf") as full, fitz.open() as brief:
    for index in (0,2,1,3,10,6,9,4,5,8):
        if index<7:
            brief.insert_pdf(full,from_page=index,to_page=index)
        else:
            rendered=full[index].get_pixmap(matrix=fitz.Matrix(1.6,1.6))
            page=brief.new_page(width=1440,height=810)
            page.insert_image(page.rect,stream=rendered.tobytes("jpeg",jpg_quality=94))
    brief.save(out/"Highlights.pdf",garbage=4,deflate=True)
