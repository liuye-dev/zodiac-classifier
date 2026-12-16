"""从训练集抽取样图，生成离线审阅页。放在项目根目录运行。"""
from pathlib import Path
from base64 import b64encode
from html import escape
from io import BytesIO
from random import Random
import sys
from PIL import Image, ImageOps
from zodiac.common import ROOT, LABELS, CHINESE

root = ROOT / "datasets/signs_clean/train"
rng = Random(int(sys.argv[1]) if len(sys.argv) > 1 else 42)
page = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>十二生肖训练集样例</title>
<style>body{font:16px "Microsoft YaHei",sans-serif;margin:16px auto;max-width:1200px;color:#162940}
header{position:sticky;top:0;background:white;padding:10px;z-index:1}button{padding:8px 12px}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
label{padding:6px;border:2px solid #eee;text-align:center;cursor:pointer;min-width:0}
label:has(:checked){border-color:#007b70}img{width:100%;height:175px;object-fit:contain;display:block}
small{display:block;overflow-wrap:anywhere}body.show main{grid-template-columns:repeat(4,1fr)}
.show label:not(:has(:checked)),.show small,.show input,.show span{display:none}
.show label{border:0}.show img{height:23vh} @media print{header{display:none}}</style>
<header><button onclick="toggleView()">展示所选图片 / 返回抽查</button> <span>每行同一类，请核对三张图片后点选一张。刷新页面将重置选择。</span></header><main>''']
for i, (name, cn) in enumerate(zip(LABELS, CHINESE)):
    paths = sorted(p for p in (root/name).rglob('*') if p.is_file() and
                   p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'})
    if len(paths) < 3:
        raise SystemExit(f'请检查目录 {root/name}，可选图片少于 3 张。')
    for p in rng.sample(paths, 3):
        with Image.open(p) as raw:
            w, h = raw.size
            im = ImageOps.exif_transpose(raw).convert('RGB')
            im.thumbnail((520, 420))
            buf = BytesIO()
            im.save(buf, 'JPEG', quality=90)
        data = b64encode(buf.getvalue()).decode()
        page.append(f'<label><img src="data:image/jpeg;base64,{data}" alt="{cn}"><input type="radio" name="c{i}">{cn} · {name}<small>{w} × {h}　{escape(p.relative_to(ROOT).as_posix())}</small></label>')
page.append('''</main><script>function toggleView(){
let n=document.querySelectorAll("input:checked").length;
if(n!==12){alert("还有 "+(12-n)+" 类没有选择");return}
document.body.classList.toggle("show");window.scrollTo(0,0)}</script></html>''')
out = ROOT / "docs/figures/sample-review.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(''.join(page), encoding='utf-8')
print(out)
