"""Generate an offline rectangle mask editor; no server or frontend dependencies."""

import base64
from pathlib import Path


def make_editor(image: Path, output: Path):
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.open(image).convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    html = """<!doctype html><meta charset="utf-8"><title>GameSplat mask editor</title>
<style>body{font:16px system-ui;background:#202328;color:#eee;margin:24px}
canvas{max-width:100%;touch-action:none;cursor:crosshair}button,select{font:inherit;margin:8px;padding:8px}</style>
<h1>GameSplat manual masks</h1><p>Drag rectangles over HUD elements. Red excludes; green restores automatic exclusions.
Exclusions take precedence. Download JSON, then pass it with --manual. Coordinates are normalized.</p>
<select id="mode"><option value="exclude">Exclude</option><option value="include">Restore</option></select>
<button id="undo">Undo</button><button id="save">Download manual-mask.json</button><br><canvas id="c"></canvas>
<script>
const c=document.querySelector('#c'), ctx=c.getContext('2d'), im=new Image(), rects=[];
let start=null, drag=null;
im.onload=()=>{c.width=im.width;c.height=im.height;draw()};
im.src='data:image/png;base64,IMAGE';
function point(e){const r=c.getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))]}
function draw(){ctx.drawImage(im,0,0);for(const r of [...rects,...(drag?[drag]:[])]){
ctx.fillStyle=r.mode==='exclude'?'#ff005566':'#00ff7766';ctx.fillRect(r.a[0]*c.width,r.a[1]*c.height,(r.b[0]-r.a[0])*c.width,(r.b[1]-r.a[1])*c.height)}}
c.onpointerdown=e=>{start=point(e);c.setPointerCapture(e.pointerId)};
c.onpointermove=e=>{if(start){drag={a:start,b:point(e),mode:document.querySelector('#mode').value};draw()}};
c.onpointerup=e=>{if(start){const b=point(e);if(Math.abs(start[0]-b[0])*c.width>2&&Math.abs(start[1]-b[1])*c.height>2)rects.push({a:start,b,mode:document.querySelector('#mode').value});start=drag=null;draw()}};
c.onpointercancel=()=>{start=drag=null;draw()};
document.querySelector('#undo').onclick=()=>{rects.pop();draw()};
document.querySelector('#save').onclick=()=>{const out={include:[],exclude:[]};for(const {a,b,mode} of rects)out[mode].push([a,[b[0],a[1]],b,[a[0],b[1]]]);
const url=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));const link=document.createElement('a');link.href=url;link.download='manual-mask.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
</script>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html.replace("IMAGE", encoded))
