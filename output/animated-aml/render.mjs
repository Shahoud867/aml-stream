/* Run with Node.js. Set SHARP_MODULE and FFMPEG_BIN if they are not on the default paths. */
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import {dirname,join} from 'node:path';
import {readFileSync,writeFileSync} from 'node:fs';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {frameAt,svgAt,total} from './architecture.mjs';

const folder=dirname(fileURLToPath(import.meta.url));
const require=createRequire(import.meta.url);
const sharp=require(process.env.SHARP_MODULE || 'sharp');
const ffmpeg=process.env.FFMPEG_BIN || 'ffmpeg';
const width=1600,height=900,fps=24;
const video=join(folder,'AML_Methodology.mp4');
const svg=Buffer.from(svgAt(6,1));
await sharp(svg,{density:144}).resize(3200,1800).png().toFile(join(folder,'AML_Methodology.png'));

function run(args,options={}){
  const child=spawn(ffmpeg,args,{stdio:['ignore','inherit','inherit'],...options});
  const completed=once(child,'exit').then(([code])=>{if(code!==0)throw new Error('FFmpeg failed with exit '+code);});
  return {child,completed};
}
if(!process.argv.includes('--static')){
  const {child,completed}=run([
    '-hide_banner','-loglevel','warning','-y','-f','rawvideo','-pix_fmt','rgb24',
    '-s',width+'x'+height,'-r',String(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast',
    '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',video
  ],{stdio:['pipe','inherit','inherit']});
  const count=total*fps;
  for(let i=0;i<count;i+=6){
    const batch=Array.from({length:Math.min(6,count-i)},(_,j)=>(i+j)/fps);
    const frames=await Promise.all(batch.map(seconds=>sharp(Buffer.from(frameAt(seconds))).removeAlpha().raw().toBuffer()));
    for(const buffer of frames){
      if(!child.stdin.write(buffer))await once(child.stdin,'drain');
    }
    if(i%(fps*10)===0)console.log(Math.round(i/fps)+' s / '+total+' s');
  }
  child.stdin.end();
  await completed;
  await run(['-hide_banner','-loglevel','warning','-y','-i',video,'-vf',
    'fps=6,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4',
    '-loop','0',join(folder,'AML_Methodology.gif')]).completed;
}

const animationCode=readFileSync(join(folder,'architecture.mjs'),'utf8').replace(/^export /gm,'');
const markup=String.raw`<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Animated AML methodology</title>
<style>
:root{color-scheme:light;font-family:Arial,sans-serif;background:#F5F1E4;color:#164536}*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px}
main{width:min(1360px,100%)} #art{width:100%;aspect-ratio:16/9;display:block;border:1px solid #BDC9BC;border-radius:12px;overflow:hidden;background:#F5F1E4}
#art svg{width:100%;height:100%;display:block}.controls,nav{display:flex;align-items:center;gap:12px;margin-top:15px;flex-wrap:wrap}
button{appearance:none;border:1px solid #AABDB0;background:#FFFBF1;color:#164536;padding:9px 13px;border-radius:7px;font:600 14px Arial;cursor:pointer}
button:hover,button[aria-current=true]{background:#DCE7D7}button:focus-visible,input:focus-visible{outline:3px solid #338064;outline-offset:2px}
input{flex:1;min-width:115px;accent-color:#164536}output{min-width:110px;font-variant-numeric:tabular-nums;text-align:right}
</style></head>
<body><main aria-label="Animated streaming anti-money laundering methodology">
<div id="art"></div>
<div class="controls"><button id="play" type="button">Play</button><button id="reset" type="button">Restart</button><input id="seek" type="range" min="0" step="0.01" aria-label="Animation timeline"><output id="time"></output></div>
<nav id="chapters" aria-label="Jump to chapter"></nav>
</main><script>`+animationCode+String.raw`
const art=document.getElementById('art'),seek=document.getElementById('seek'),play=document.getElementById('play'),time=document.getElementById('time');
const nav=document.getElementById('chapters');let at=0,start=0,playing=false,raf=0,last=-1;
seek.max=total;
const timeText=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
const choices=[];
let offset=0;
for(let i=0;i<length.length;i++){
 const from=offset,k=document.createElement('button');
 k.type='button';k.textContent=i===6?'Overview':shorter[i];
 k.addEventListener('click',()=>{go(from+(playing?.12:length[i]*.91));});
 nav.append(k);choices.push(k);offset+=length[i];
}
function draw(force=false){
 const stamp=Math.floor(at*30);
 if(force||stamp!==last){art.innerHTML=frameAt(at);last=stamp;}
 seek.value=at;time.value=timeText(at)+' / '+timeText(total);
 const [i]=positionAt(at);choices.forEach((b,j)=>b.setAttribute('aria-current',String(i===j)));
}
function stop(){playing=false;cancelAnimationFrame(raf);play.textContent='Play';}
function go(s){at=Math.min(total,Math.max(0,s));if(playing)start=performance.now()-at*1000;draw(true);}
function tick(t){if(!playing)return;at=Math.min(total,(t-start)/1000);draw();if(at>=total)stop();else raf=requestAnimationFrame(tick);}
play.addEventListener('click',()=>{if(playing){stop();return;}if(at>=total)at=0;start=performance.now()-at*1000;playing=true;play.textContent='Pause';raf=requestAnimationFrame(tick);});
document.getElementById('reset').addEventListener('click',()=>go(0));
seek.addEventListener('input',()=>go(Number(seek.value)));
draw(true);
</script></body></html>`;
writeFileSync(join(folder,'AML_Methodology.html'),markup);
