/* Editable visual source shared by the browser player, exports, and Figma. */
export const WIDTH = 1600;
export const HEIGHT = 900;
export const theme = {
  ivory:'#F5F1E4', paper:'#FFFBF1', forest:'#164536', sage:'#DCE7D7',
  olive:'#D8E2A8', ink:'#252D27', muted:'#4D5F55', line:'#BDC9BC',
  green:'#338064', red:'#963D35', terra:'#C97860', rose:'#F0D8D0',
  gray:'#EEEADF', white:'#FFFFFF'
};
export const length = [9,11,14,18,14,14,9];
export const headings = [
  'Incoming transaction stream','Stream & tail gate','Causal horizon slicer',
  'Dual-family streaming detectors','Adaptive horizon policy','Interdiction & Stoppable Value','The complete methodology'
];
const shorter = ['Stream','Tail gate','Causal slice','Detectors','Policy','Interdiction'];
const subs = [
  'A payment is a directed edge with a timestamp and transaction attributes.',
  'The documented core is evaluated separately from the undocumented simulator drain tail.',
  'The decision time determines which transactions can enter either detector.',
  'Both branches see the same allowed context. Each produces its own probability score.',
  'Recheck transactions at calibrated checkpoints within a daily analyst budget.',
  'The same suspicious attempt can be actionable or already settled, depending on alert time.',
  'Audit the benchmark, bound the information, and measure what an alert can still stop.'
];
export const total = length.reduce((sum,n)=>sum+n,0);
const bound=(x,min=0,max=1)=>Math.max(min,Math.min(max,x));
const mix=(a,b,p)=>a+(b-a)*p;
const ease=p=>{const n=bound(p);return n*n*(3-2*n);};
const fade=(p,start,span=.1)=>ease((p-start)/span);
const c=k=>theme[k]||k;
const fmt=n=>Number(n.toFixed(3));
function builder(p) {
  const groups=[];
  let g;
  function group(name,at=0,span=.09) {
    g={name,at,span,opacity:at<=0?1:fade(p,at,span),items:[]};groups.push(g);
  }
  group('Canvas');
  const add=(type,opts)=>g.items.push({type,...opts});
  const rect=(x,y,w,h,fill,r=0,stroke='',sw=1)=>add('rect',{x,y,w:Math.max(w,0.1),h,fill,r,stroke,sw});
  const circle=(x,y,r,fill,stroke='',sw=1)=>add('circle',{x,y,r,fill,stroke,sw});
  const line=(x,y,x2,y2,stroke='forest',sw=2,dash='')=>add('line',{x,y,x2,y2,stroke,sw,dash});
  const path=(d,fill='',stroke='',sw=2,dash='')=>add('path',{d,fill,stroke,sw,dash});
  const text=(s,x,y,size=22,o={})=>add('text',{s,x,y,size,w:o.w||730,fill:o.fill||'ink',bold:o.bold||false,align:o.align||'left',serif:o.serif||false,ls:o.ls||0});
  function arrow(x,y,x2,y2,stroke='forest',sw=2.3,dash='',dist=11) {
    const a=Math.atan2(y2-y,x2-x); const u=x2-dist*Math.cos(a),v=y2-dist*Math.sin(a);
    line(x,y,u,v,stroke,sw,dash);
    path(`M ${x2} ${y2} L ${fmt(u+dist*.49*Math.sin(a))} ${fmt(v-dist*.49*Math.cos(a))} L ${fmt(u-dist*.49*Math.sin(a))} ${fmt(v+dist*.49*Math.cos(a))} Z`,stroke);
  }
  const centered=(s,x,y,size,o={})=>text(s,x,y,size,{...o,align:'center',w:o.w||290});
  function boxLabel(s,x,y,w,h,fill='sage',color='forest',size=19){
    rect(x,y,w,h,fill,8);centered(s,x+w/2,y+h/2+size*.33,size,{fill:color,bold:true,w:w-10});
  }
  const dotOn=(x,y,x2,y2,progress,col='green',r=7)=>circle(mix(x,x2,bound(progress)),mix(y,y2,bound(progress)),r,col);
  const cross=(x,y,r=8,col='red')=>{line(x-r,y-r,x+r,y+r,col,2.5);line(x-r,y+r,x+r,y-r,col,2.5);};
  function account(x,y,label,r=35,fill='paper',stroke='forest'){
    circle(x,y,r,fill,stroke,2.5);centered(label,x,y+8,r*.78,{fill:fill==='forest'?'white':'forest',bold:true,w:r*2});
  }
  function edge(a,b,col='green',w=3){
    const angle=Math.atan2(b[1]-a[1],b[0]-a[0]);
    const r1=a[2]||0,r2=b[2]||0;
    arrow(a[0]+r1*Math.cos(angle),a[1]+r1*Math.sin(angle),b[0]-r2*Math.cos(angle),b[1]-r2*Math.sin(angle),col,w);
  }
  function shield(x,y,s=1){
    path(`M ${x} ${y-38*s} L ${x+33*s} ${y-26*s} V ${y+4*s} Q ${x+33*s} ${y+26*s} ${x} ${y+40*s} Q ${x-33*s} ${y+26*s} ${x-33*s} ${y+4*s} V ${y-26*s} Z`,'forest');
    path(`M ${x-14*s} ${y} L ${x-4*s} ${y+10*s} L ${x+15*s} ${y-11*s}`,'','white',3.3*s);
  }
  return {groups,group,rect,circle,line,path,text,centered,arrow,boxLabel,dotOn,cross,account,edge,shield};
}
function shell(v,i,p){
  v.rect(0,0,WIDTH,HEIGHT,'ivory');
  v.group('Chapter labels',i===0?.055:0,.09);
  v.text('THE REAL-TIME PARADOX IN STREAMING AML',72,59,17,{fill:'forest',bold:true,ls:2.6});
  v.text(i===6?'SYSTEM OVERVIEW':`METHOD ${String(i+1).padStart(2,'0')} / 06`,1528,59,16,{fill:'muted',align:'right',w:250,ls:2});
  v.line(72,79,1528,79,'line',1.4);
  v.text(headings[i],72,148,i===6?53:57,{fill:'forest',serif:true,bold:true,w:1450});
  v.text(subs[i],74,190,24,{fill:'muted',w:1430});
  v.line(72,815,1528,815,'line',1.3);
  shorter.forEach((label,j)=>{
    const x=73+j*242.5;
    v.rect(x,836,222,3,i===6||j<=i?'forest':'line',1.5);
    v.text(label,x,871,17,{bold:i===j||i===6,fill:i===j||i===6?'forest':'muted',w:220});
  });
}
function stream(v,p){
  const A=[186,425,45],B=[513,425,45],C=[840,425,45],D=[435,639,33],E=[741,638,33];
  v.group('Stream lanes',.11);
  v.text('DIRECTED ACCOUNT GRAPH',86,260,17,{fill:'muted',bold:true,ls:2});
  v.line(984,245,984,729,'line',1.4);
  v.text('TRANSACTIONS IN ARRIVAL ORDER',1041,260,17,{fill:'muted',bold:true,ls:1.8,w:480});
  v.text('Time',1050,331,18,{fill:'muted',bold:true,w:110});v.text('From → to',1145,331,18,{fill:'muted',bold:true,w:180});v.text('Amount',1390,331,18,{fill:'muted',bold:true,w:110});
  v.line(1038,349,1513,349,'line',1.5);
  v.group('First accounts',.19);
  v.account(...A.slice(0,2),'A',45);v.account(...B.slice(0,2),'B',45);v.account(...C.slice(0,2),'C',45);
  const edges=[[A,B,'A → B','t₁','a₁'],[B,C,'B → C','t₂','a₂'],[B,D,'B → D','t₃','a₃'],[D,E,'D → E','t₄','a₄']];
  edges.forEach(([a,b,edge,t,amt],i)=>{
    const s=.29+i*.115;
    v.group('Transfer '+edge,s,.07);
    if(i>1)v.account(b[0],b[1],i===2?'D':'E',33,'sage');
    v.edge(a,b,'forest',2.7);
    const above=i<2?-27:i===2?-7:28;
    v.centered(t+'  ·  '+amt,(a[0]+b[0])/2+(i===2?-42:0),(a[1]+b[1])/2+above,20,{bold:true,fill:'forest',w:140});
    const y=402+i*63;
    v.rect(1038,y-30,475,49,i%2?'paper':'sage',8);
    v.text(t,1051,y,21,{bold:true,w:80});v.text(edge,1145,y,23,{w:170});v.text(amt,1390,y,22,{bold:true,fill:'forest',w:80});
    const q=(p-s)/.115;
    if(q>0&&q<1){v.group('Moving payment '+edge,s,.02);v.dotOn(a[0],a[1],b[0],b[1],ease(q),'green',7.5);}
  });
  v.group('Transaction attributes and ordering',.69);
  v.text('Amount  ·  currency  ·  payment format',1041,681,21,{fill:'forest',bold:true,w:480});
  v.text('Normalization is fitted on training data.',1041,720,19,{fill:'muted',w:480});
  v.text('Schematic transfers in chronological order',86,751,19,{fill:'muted',w:780});
}
function audit(v,p){
  const x=94,w=1412,cut=1065,y=342;
  v.group('Benchmark timeline',.07);
  const bands=[[x,390,'Training','sage'],[484,214,'Validation','gray'],[698,367,'Documented core test','sage'],[cut,441,'Simulator drain tail','rose']];
  bands.forEach(([l,ww,label,f])=>{v.rect(l,y,ww-2,138,label==='Simulator drain tail'&&p<.46?'gray':f,7);v.centered(label,l+ww/2,y+41,24,{bold:true,fill:f==='rose'?'red':'forest',w:ww-15});});
  v.arrow(x,518,x+w,518,'muted',2);
  v.circle(112,278,7,'muted');v.text('Background transaction',132,285,20,{fill:'muted',w:290});
  v.circle(455,278,7,'terra');v.text('Illicit campaign transaction',475,285,20,{fill:'muted',w:350});
  const base=[111,154,195,223,278,309,368,411,463,490,521,563,613,658,702,739,780,832,874,918,957,997,1035];
  base.forEach((xx,i)=>{v.group('Ordinary transfer '+(i+1),.12+i*.012,.06);v.circle(xx,y+92+(i%3-1)*10,5.2,'muted');});
  [310,606,768,958,1090,1159,1201,1258,1307,1366,1418,1475].forEach((xx,i)=>{
    v.group('Illicit event '+(i+1),.20+i*.025,.07);v.circle(xx,y+103+(i%3-1)*12,7,'terra');
  });
  v.group('Documented cutoff and audit decision',.47,.10);
  v.line(cut,y-34,cut,545,'red',4,'8 6');v.centered('Documented cutoff',cut,y-46,20,{fill:'red',bold:true,w:260});
  v.text('Core evaluation retains its illicit events.',98,575,22,{fill:'forest',bold:true,w:620});
  v.text('Audit the tail separately.',1092,575,22,{fill:'red',bold:true,w:410});
  v.group('HI-Small prevalence comparison',.66);
  v.line(95,610,1505,610,'line',1.2);
  v.text('HI-Small illicit share',96,661,22,{bold:true,fill:'muted',w:400});
  v.text('0.111%',515,702,57,{fill:'forest',serif:true,bold:true,w:240});
  v.text('Documented core test',516,740,20,{fill:'muted',w:264});
  v.arrow(827,685,999,685,'muted',2.6);
  v.text('59.1%',1065,702,57,{fill:'red',serif:true,bold:true,w:220});
  v.text('Undocumented tail',1066,740,20,{fill:'muted',w:250});
  v.text('Timeline schematic',96,760,17,{fill:'muted',w:350});
}
function slicer(v,p){
  const l=110,r=1490,arr=606,cut=mix(arr,1088,ease((p-.20)/.33)),axis=354;
  v.group('Permitted context on the time axis',.08);
  v.rect(l,265,cut-l,143,'sage',12);
  v.rect(cut,265,r-cut,143,'rose',12);
  v.text('Available at decision time',l+23,311,23,{fill:'forest',bold:true,w:410});
  v.text('Later transactions blocked',r-25,311,22,{fill:'red',bold:true,align:'right',w:345});
  v.arrow(l+12,axis,r-10,axis,'muted',2.2);
  [165,253,348,449,520,729,812,914,1035,1179,1293,1392].forEach(x=>{
    if(x<cut)v.circle(x,axis,7,'green');else v.cross(x,axis,6,'red');
  });
  v.circle(arr,axis,13,'paper','forest',3);
  v.line(cut,252,cut,415,'forest',3);
  v.centered('tᵢ  ·  target arrives',arr,445,20,{fill:'forest',bold:true,w:240});
  if(cut>arr+118){
    v.line(arr,393,cut,393,'forest',1.5);v.line(arr,386,arr,400,'forest',1.5);
    v.centered('Wait H',(arr+cut)/2,389,19,{fill:'forest',bold:true,w:100});
    v.centered('tᵢ + H  ·  decision',cut,445,20,{fill:'forest',bold:true,w:245});
  }
  v.group('Sorted temporal CSR and search probes',.38);
  v.text('TIME-SORTED CSR INDEX',110,506,17,{fill:'muted',bold:true,ls:1.5,w:420});
  const final=p>.76, probe=p<.52?5:p<.62?8:p<.71?6:7;
  const low=p<.52?0:p<.62?6:p<.71?6:7, high=p<.62?11:p<.71?8:8;
  ['Out','In','Pair'].forEach((row,j)=>{
    const yy=535+j*45;
    v.text(row,115,yy+24,18,{bold:true,fill:'muted',w:58});
    for(let i=0;i<12;i++)v.rect(185+i*70,yy,61,32,final?(i<=7?'sage':'rose'):i===probe?'olive':i>=low&&i<=high?'sage':'gray',4,i===probe&&!final?'forest':'');
  });
  const px=final?185+8*70-5:185+probe*70+30;
  v.line(px,526,px,662,final?'forest':'green',3,final?'':'5 4');
  v.text(final?'Slice after the last allowed event':'Binary search narrows the timestamps',1065,573,22,{bold:true,fill:'forest',w:430});
  v.text(final?'Keep the prefix for both detectors.':'Compare a midpoint to the cutoff.',1066,610,19,{fill:'muted',w:425});
  v.group('Causal equation and the nine experimental horizons',.66);
  v.text('V(eᵢ, H) = {eⱼ : tⱼ ≤ tᵢ + H, j ≠ i}',112,717,28,{fill:'forest',bold:true,w:800});
  v.text('For finite H > 0. At H = 0, keep strictly earlier events in arrival order.',112,750,18,{fill:'muted',w:1140});
  v.text('Evaluation horizons   0 s  ·  1 s  ·  1 min  ·  10 min  ·  1 h  ·  6 h  ·  24 h  ·  72 h  ·  ∞ (offline)',112,786,19,{fill:'forest',bold:true,w:1400});
}
function tree(v,x,y,s=1,col='forest'){
  const pts=[[0,0],[-25,35],[25,35],[-37,68],[-13,68],[13,68],[37,68]];
  [[0,1],[0,2],[1,3],[1,4],[2,5],[2,6]].forEach(([a,b])=>v.line(x+pts[a][0]*s,y+pts[a][1]*s,x+pts[b][0]*s,y+pts[b][1]*s,col,1.8));
  pts.forEach(([a,b],i)=>i<3?v.circle(x+a*s,y+b*s,5*s,i===0?col:'paper',col,1.5):v.rect(x+a*s-4*s,y+b*s-4*s,8*s,8*s,i%2?'olive':'sage',1,col,1));
}
function detectors(v,p){
  v.group('Shared causal prefix branches to both models',.06);
  v.rect(142,240,1380,242,'paper',20,'line',1.2);
  v.rect(142,516,1380,240,'paper',20,'line',1.2);
  v.text('Streaming TD-GNN',174,279,27,{fill:'forest',bold:true,w:345});
  v.text('Streaming LightGBM',174,557,27,{fill:'forest',bold:true,w:345});
  v.circle(91,497,10,'forest');
  v.path('M 91 497 V 382 H 140 M 91 497 V 658 H 140','','forest',2.4);
  v.arrow(115,382,142,382,'forest',2.4);v.arrow(115,658,142,658,'forest',2.4);
  v.group('TD-GNN target edge and causal two-hop neighborhood',.16);
  const U=[310,379,24],V=[379,379,24],l1=[265,341,12],l2=[265,417,12],r1=[424,341,12],r2=[424,417,12];
  const ll=[220,319,9],ll2=[220,440,9],rr=[465,319,9],rr2=[465,440,9];
  v.edge(U,V,'forest',3.1);v.account(U[0],U[1],'u',24,'forest');v.account(V[0],V[1],'v',24,'forest');
  v.group('TD-GNN first-hop incoming and outgoing edges',.24);
  [[l1,U,'green'],[U,l2,'forest'],[V,r1,'forest'],[r2,V,'green']].forEach(([a,b,k],i)=>{
    v.edge(a,b,k,2.0);
    if(p>.27&&p<.41){const q=(p-.27)/.14;v.dotOn(a[0],a[1],b[0],b[1],q,i%2?'forest':'green',4);}
  });
  [l1,l2,r1,r2].forEach(a=>v.circle(a[0],a[1],a[2],'sage','forest',1.5));
  v.group('TD-GNN second-hop causal edges',.33);
  [[ll,l1],[l2,ll2],[r1,rr],[rr2,r2]].forEach(([a,b])=>v.edge(a,b,'green',1.6));
  [ll,ll2,rr,rr2].forEach(a=>v.circle(a[0],a[1],a[2],'paper','green',1.5));
  v.centered('Causal two-hop ego graph',345,468,17,{fill:'muted',bold:true,w:280});
  v.group('Training features and CSR temporal windows',.18);
  v.text('Numba CSR windows',180,600,19,{fill:'muted',bold:true,w:320});
  [[300,'72 h'],[218,'24 h'],[135,'6 h']].forEach(([w,label],i)=>{
    v.text(label,183,637+i*34,18,{fill:'muted',w:70});
    v.rect(252,624+i*34,w,16,i===0?'sage':i===1?'olive':'green',4);
  });
  v.line(552,617,552,722,'forest',2.3);
  v.group('TD-GNN directional encoding',.44);
  v.arrow(484,382,581,382,'green',2.0);
  v.centered('Directional encoding',696,317,20,{bold:true,fill:'forest',w:220});
  v.boxLabel('Incoming flow',589,332,214,37,'sage','forest',17);
  v.boxLabel('Outgoing flow',589,384,214,37,'olive','forest',17);
  v.centered('Attributes + log time offsets',696,455,17,{fill:'muted',w:255});
  v.group('LightGBM constructs the feature vector',.45);
  v.arrow(563,650,621,650,'forest',2);
  v.text('126-feature vector',636,603,20,{bold:true,fill:'forest',w:365});
  const cells=25;
  for(let i=0;i<cells;i++)if(p>.46+i*.008)v.rect(637+i*14,629,12,29,i<4?'forest':i%3?'olive':'sage',2);
  v.text('17 base + 109 causal structural',636,692,18,{fill:'forest',bold:true,w:420});
  v.text('Past windows · Pair history · Motif counts',636,724,17,{fill:'muted',w:450});
  v.group('TD-GNN masked symmetric pooling',.60);
  v.arrow(812,382,875,382,'green',2);
  v.centered('Masked symmetric pool',986,317,20,{bold:true,fill:'forest',w:245});
  [55,86,39].forEach((h,i)=>{
    v.rect(905+i*66,414-h,43,h,i===1?'forest':'green',4);
    v.centered(['Mean','Max','log(1+c)'][i],927+i*66,442,15.5,{bold:true,fill:'muted',w:74});
  });
  v.group('LightGBM boosted decisions and probability',.69);
  v.arrow(997,648,1057,648,'forest',2);
  [1104,1211].forEach(x=>tree(v,x,614,.81,'forest'));
  v.centered('Boosted trees',1159,724,18,{bold:true,fill:'forest',w:200});
  v.arrow(1261,651,1322,651,'forest',2);
  v.boxLabel('GBT score',1328,624,158,51,'olive','forest',24);
  v.centered('Policy input',1407,712,17,{fill:'muted',w:140});
  v.group('TD-GNN MLP head and probability',.73);
  v.arrow(1086,381,1131,381,'green',2);
  const columns=[[[1150,350],[1150,382],[1150,414]],[[1198,363],[1198,401]],[[1241,382]]];
  for(let i=0;i<2;i++)for(const [x,y] of columns[i])for(const [u,w] of columns[i+1])v.line(x,y,u,w,'green',1.3);
  columns.flat().forEach(([x,y],i)=>v.circle(x,y,5.5,i===5?'forest':'sage','forest',1.15));
  v.centered('MLP head',1197,450,16,{fill:'muted',bold:true,w:140});
  v.arrow(1251,382,1322,382,'green',2);
  v.boxLabel('GNN score',1328,354,158,51,'sage','forest',24);
  v.centered('Model comparison',1407,438,17,{fill:'muted',w:175});
  if(p>.78&&p<.94){
    v.group('Parallel score delivery',.77,.025);
    const q=ease((p-.78)/.16);
    v.dotOn(1252,382,1321,382,q,'green',5);
    v.dotOn(1263,651,1320,651,q,'forest',5);
  }
}
function policy(v,p){
  v.group('Model scores and the policy input',.08);
  v.boxLabel('GNN score',99,255,160,55,'sage','forest',22);
  v.text('Model comparison',280,291,20,{fill:'muted',w:260});
  v.boxLabel('GBT score',99,327,160,55,'olive','forest',22);
  v.arrow(267,356,425,356,'forest',3);
  v.text('LightGBM enters the adaptive rule',444,364,21,{bold:true,fill:'forest',w:495});
  v.line(1024,242,1024,740,'line',1.4);
  v.group('Five sequential policy checkpoints',.21);
  const xs=[156,337,518,699,880], labels=['1 s','10 min','1 h','6 h','24 h'];
  const active=p<.45?0:p<.62?1:2;
  v.text('ADAPTIVE CHECKPOINTS',99,449,17,{bold:true,fill:'muted',ls:1.8,w:430});
  v.arrow(99,513,958,513,'muted',2.35);
  xs.forEach((x,i)=>{
    v.circle(x,513,i===active?21:14,i===active?'forest':i<active?'sage':'paper','forest',i===active?3:1.7);
    if(i===active)v.circle(x,513,6,'olive');
    v.centered(labels[i],x,564,22,{bold:i===active,fill:'forest',w:130});
  });
  for(let i=0;i<Math.min(active,2);i++)v.centered('Wait',xs[i],603,17,{fill:'muted',w:95});
  if(active===2)v.centered('Alert',xs[2],603,17,{bold:true,fill:'forest',w:100});
  if(active<2){
    const q=bound((p-(active===0?.27:.45))/(active===0?.18:.17));
    v.path(`M ${xs[active]} 618 Q ${xs[active]+90} 690 ${xs[active+1]} 618`,'','green',2.25,'6 5');
    v.dotOn(xs[active],628,xs[active+1],628,ease(q),'green',5.5);
  }
  v.group('Illustrative threshold comparisons',.29);
  v.text(active<2?'sⱼ < τⱼ   Wait for the next checkpoint':'sⱼ ≥ τⱼ   Alert at the first qualifying checkpoint',99,703,27,{fill:'forest',bold:true,w:855});
  v.text(active<2?'Re-slice permitted context and score again.':'If no checkpoint qualifies, pass after 24 h.',99,744,19,{fill:'muted',w:810});
  v.group('Daily analyst budget and allocation',.44);
  v.text('DAILY ANALYST CAPACITY',1083,270,17,{bold:true,fill:'muted',ls:1.5,w:406});
  v.text('B ∈ {100, 500, 2000}',1083,324,31,{bold:true,fill:'forest',w:410});
  for(let i=0;i<8;i++)v.rect(1083+i*49,370,41,40,i<4+(active===2?1:0)?'forest':'paper',5,'line',1);
  v.text('An alert uses one available slot.',1083,453,20,{fill:'muted',w:410});
  v.text('Allocation αⱼ and threshold τⱼ',1083,532,21,{bold:true,fill:'forest',w:420});
  v.text('are calibrated on validation data.',1083,564,19,{fill:'muted',w:420});
  v.text('Permitted context at this checkpoint',1083,617,17,{fill:'muted',bold:true,w:425});
  for(let i=0;i<8;i++)v.rect(1083+i*49,638,40,13,i<3+active?'sage':'rose',3);
  v.text('Capacity and score path are schematic.',1083,709,17,{fill:'muted',w:425});
}
function interdiction(v,p){
  const xs=[522,779,1177], axis1=351,axis2=553,alert=955,late=1394;
  v.group('Two paths along one transfer timeline',.08);
  v.text('Illustrative laundering attempt',95,255,18,{bold:true,fill:'muted',ls:1.2,w:450});
  v.centered('Placement',xs[0],262,20,{fill:'muted',bold:true,w:150});
  v.centered('Layering',xs[1],262,20,{fill:'muted',bold:true,w:150});
  v.centered('Exit',xs[2],262,20,{fill:'muted',bold:true,w:150});
  v.line(xs[2]+49,288,xs[2]+49,640,'line',1.6,'6 6');
  v.text('Funds leave the actionable perimeter',1250,263,18,{fill:'muted',w:320});
  v.text('Early alert',96,330,33,{fill:'forest',serif:true,bold:true,w:350});
  v.text('Alert before exit',97,372,20,{fill:'forest',w:350});
  v.text('Late alert',96,532,33,{fill:'red',serif:true,bold:true,w:350});
  v.text('Alert after exit',97,575,20,{fill:'red',w:350});
  v.arrow(xs[0]+28,axis1,xs[1]-29,axis1,'forest',2.5);
  v.arrow(xs[1]+28,axis1,alert-40,axis1,'forest',2.5);
  v.line(alert+39,axis1,xs[2]-28,axis1,'green',2,'7 6');
  v.arrow(xs[0]+28,axis2,xs[1]-29,axis2,'muted',2.5);
  v.arrow(xs[1]+28,axis2,xs[2]-29,axis2,'red',2.5);
  v.arrow(xs[2]+29,axis2,late-25,axis2,'red',2.5);
  [axis1,axis2].forEach(yy=>xs.forEach((xx,i)=>v.account(xx,yy,['A','B','C'][i],24,i===2?'gray':'paper',yy===axis2&&i===2?'red':'forest')));
  v.group('Illicit capital travels through the chain',.24);
  const q=ease((p-.24)/.37);
  v.dotOn(xs[0]+37,axis1,alert-49,axis1,q,'green',8);
  v.dotOn(xs[0]+37,axis2,late-57,axis2,ease((p-.24)/.49),'terra',8);
  v.group('Early alert halts downstream transfers',.42);
  v.shield(alert,axis1,.93);
  v.centered('Alert τ*',alert,299,19,{bold:true,fill:'forest',w:122});
  v.text('Remaining value intercepted',992,425,20,{bold:true,fill:'forest',w:415});
  v.group('Late alert after cash-out',.64);
  v.cross(late,axis2,14,'red');
  v.centered('Late alert',late,512,19,{fill:'red',bold:true,w:155});
  v.text('This attempt has already settled.',995,615,20,{bold:true,fill:'red',w:465});
  v.group('Stoppable Value and operational takeaway',.76);
  v.rect(95,656,1410,131,'sage',13);
  v.text('SV_B  =  Intercepted illicit capital / Total illicit test capital',121,710,34,{fill:'forest',serif:true,bold:true,w:1370});
  v.text('Dollar-weighted share, subject to B alerts per day. Rank accuracy and funds stopped answer different questions.',123,758,21,{fill:'forest',w:1350});
}
function overview(v,p){
  const x=[73,566,1059], y=[246,494], w=466,h=215;
  const titles=['Incoming stream','Stream & tail gate','Causal horizon slicer','Dual-model scoring','Adaptive policy','Stoppable Value'];
  const descriptions=[
    'Chronological transfers with amount and time',
    'HI-Small core 0.111%  ·  drain tail 59.1%',
    'Sorted CSR slice through tᵢ + H',
    'TD-GNN for comparison  ·  LightGBM for alerts',
    'Alert at the first threshold crossing',
    'Intercepted capital / total illicit test capital'
  ];
  v.group('Overview workflow connectors',.13);
  [[x[0]+w,x[1],349],[x[1]+w,x[2],349],[x[0]+w,x[1],598],[x[1]+w,x[2],598]].forEach(([a,b,c])=>v.arrow(a,c,b,c,'forest',2.5));
  v.path('M 1518 421 V 477 H 89 V 493','','forest',2.1);
  v.arrow(89,481,89,492,'forest',2.3);
  for(let i=0;i<6;i++){
    const xx=x[i%3], yy=y[Math.floor(i/3)];
    v.group('Overview / '+titles[i],.13+i*.06,.11);
    v.rect(xx,yy,w,h,i===5?'sage':'paper',13,'line',1);
    v.circle(xx+28,yy+31,14,'forest');
    v.centered(String(i+1),xx+28,yy+36,14,{fill:'white',bold:true,w:29});
    v.text(titles[i],xx+54,yy+39,23,{fill:'forest',bold:true,w:380});
    v.text(descriptions[i],xx+23,yy+192,17.8,{fill:'muted',w:425});
    const cy=yy+108,l=xx+46;
    if(i===0){
      [l+26,l+172,l+318].forEach((cx,j)=>v.account(cx,cy,['A','B','C'][j],21));
      v.arrow(l+51,cy,l+148,cy,'forest',2.2);v.arrow(l+197,cy,l+294,cy,'forest',2.2);
      v.centered('t₁  ·  a₁',l+100,cy-18,17,{fill:'forest',w:90});
      v.centered('t₂  ·  a₂',l+245,cy-18,17,{fill:'forest',w:90});
    }else if(i===1){
      ['Train','Val.','Core','Tail'].forEach((s,j)=>v.boxLabel(s,l+j*91,cy-20,87,44,j===3?'rose':j%2?'gray':'sage',j===3?'red':'forest',17));
      v.line(l+270,cy-31,l+270,cy+34,'red',2.7,'4 3');
    }else if(i===2){
      v.rect(l,cy-20,228,45,'sage',5);v.rect(l+228,cy-20,135,45,'rose',5);
      v.arrow(l+7,cy,l+352,cy,'muted',1.6);
      [33,74,131,185].forEach(j=>v.circle(l+j,cy,5,'forest'));
      [260,294,328].forEach(j=>v.cross(l+j,cy,5,'red'));
      v.line(l+228,cy-26,l+228,cy+33,'forest',2.2);
    }else if(i===3){
      v.boxLabel('TD-GNN',l+7,cy-34,139,33,'sage','forest',16);
      v.boxLabel('LightGBM',l+7,cy+11,139,33,'olive','forest',16);
      v.arrow(l+160,cy-17,l+223,cy-17,'green',1.7);v.arrow(l+160,cy+28,l+223,cy+28,'forest',1.7);
      v.text('GNN score',l+239,cy-11,17,{bold:true,fill:'forest',w:80});
      v.text('GBT score',l+239,cy+34,17,{bold:true,fill:'forest',w:80});
    }else if(i===4){
      v.arrow(l,cy,l+360,cy,'forest',1.8);
      ['1 s','10 m','1 h','6 h','24 h'].forEach((s,j)=>{
        v.circle(l+14+j*79,cy,8,j===2?'forest':'sage','forest',1.5);
        v.centered(s,l+14+j*79,cy+33,15,{fill:'forest',bold:true,w:67});
      });
    }else{
      v.account(l+28,cy,'A',19);
      v.arrow(l+52,cy,l+167,cy,'forest',2.1);
      v.shield(l+200,cy,.63);
      v.line(l+226,cy,l+346,cy,'green',1.8,'6 5');
      v.circle(l+346,cy,14,'sage','forest',1.5);
    }
  }
  v.group('Closing scientific takeaway',.54,.15);
  v.text('A good prediction only has operational value while funds remain stoppable.',73,773,29,{fill:'forest',serif:true,bold:true,w:1450});
}
const functions=[stream,audit,slicer,detectors,policy,interdiction,overview];
export function illustrate(i,p){
  const b=builder(p);shell(b,i,p);functions[i](b,p);return b.groups;
}
const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function attrs(o){
  const fill=o.fill?c(o.fill):'none',stroke=o.stroke?c(o.stroke):'none';
  return `fill="${fill}" stroke="${stroke}" stroke-width="${o.sw||1}" stroke-linecap="round" stroke-linejoin="round"${o.dash?' stroke-dasharray="'+o.dash+'"':''}`;
}
export function svgItems(items,includeText=true){
  return items.map(o=>{
    const a=attrs(o);
    switch(o.type){
      case 'rect':return `<rect x="${o.x}" y="${o.y}" width="${o.w}" height="${o.h}" rx="${o.r}" ${a}/>`;
      case 'circle':return `<circle cx="${o.x}" cy="${o.y}" r="${o.r}" ${a}/>`;
      case 'line':return `<line x1="${o.x}" y1="${o.y}" x2="${o.x2}" y2="${o.y2}" ${a}/>`;
      case 'path':return `<path d="${o.d}" ${a}/>`;
      case 'text':return includeText?`<text x="${o.x}" y="${o.y}" fill="${c(o.fill)}" text-anchor="${o.align==='center'?'middle':o.align==='right'?'end':'start'}" font-family="${o.serif?'Georgia,serif':'Arial,sans-serif'}" font-size="${o.size}" font-weight="${o.bold?700:400}" letter-spacing="${o.ls}">${escape(o.s)}</text>`:'';
      default:throw Error('Unsupported graphic object '+o.type);
    }
  }).join('');
}
export function svgAt(i,p){
  const g=illustrate(i,p).filter(x=>x.opacity>.002).map(x=>`<g opacity="${fmt(x.opacity)}" aria-label="${escape(x.name)}">${svgItems(x.items)}</g>`).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${HEIGHT}" viewBox="0 0 ${WIDTH} ${HEIGHT}" role="img" aria-label="${escape(headings[i])}">${g}</svg>`;
}
export function positionAt(second){
  let cursor=bound(second,0,total);
  for(let i=0;i<length.length;i++){
    if(cursor<length[i]||i===length.length-1)return [i,bound(cursor/length[i])];
    cursor-=length[i];
  }
}
export function frameAt(second){return svgAt(...positionAt(second));}
