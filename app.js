const $=id=>document.getElementById(id);
const tabs=['海报','视角','显现','单图','预算','传输','九组'];
const titles=['消失的三个单词','换个角度看模型','从稀疏到完整','一张照片的视差','给模型分配空间','什么时候能看到第一帧？','换一处细节再试'];
const desc=['把分界线拖到左边，试试能不能读出三个单词。','切换已有机位，观察遮挡和轮廓。','同一个训练完成的模型，逐批增加显示的高斯。','对比样例原片、深度和 17 个预渲染角度。','改变预算，比较三个已编码版本。','同一份渐进文件，比较两种加载策略。','三个指定选区，三档保留率。数据取自独立复测。'];
let current, timer=0;
const num=n=>n.toLocaleString('en-US'),delta=n=>(n>0?'+':'')+n.toFixed(2);
function group(id,labels,selected,click){
 const target=$(id);target.replaceChildren();
 labels.forEach((name,i)=>{
  const b=document.createElement('button');b.textContent=name;
  b.classList.toggle('on',i===selected);
  b.onclick=()=>{for(const other of target.children)other.classList.toggle('on',other===b);click(i)};
  target.append(b);
 });
}
function action(text,fn){
 $('action').hidden=!text;$('action').textContent=text;$('action').onclick=fn;
}
function numbers(items){
 $('nums').innerHTML=items.map(([name,val])=>'<div>'+name+'<strong>'+val+'</strong></div>').join('');
}
function draw(img,a,b){
 $('left').src=img;$('l').textContent=a;$('r').textContent=b;
}
function pair(nine){
 let scene=0,rate=0,tol=.3,heat=false;
 $('controls').innerHTML='<div class="numbers" id="nums"></div>'+
  (nine?'<div class="group" id="trialScenes"></div><div class="line">基准保留率<div id="rates" class="group"></div></div>':'')+
  '<div class="line">框外允许下降<div class="group" id="limits"></div></div>';
 $('hintText').textContent='左右拖动，比较同一位置';
 $('controls').insertAdjacentHTML('beforeend','<div id="comparison" class="group"></div>');
 group('comparison',['普通压缩','滑动对比','保护结果'],1,i=>{
  $('drag').value=[100,45,0][i];$('drag').oninput()
 });
 $('right').hidden=false;$('drag').hidden=false;
 $('drag').value=45;
 $('drag').oninput=()=>{
  const v=+$('drag').value;
  $('stage').style.setProperty('--x',v+'%');
  $('split').hidden=v===0||v===100;
  $('l').hidden=v===0;$('r').hidden=v===100;
  if($('comparison'))Array.from($('comparison').children).forEach((b,i)=>b.classList.toggle('on',i===(v===0?2:v===100?0:1)))
 };
 $('drag').oninput();
 if(nine){
  group('trialScenes',['海报文字','盆栽花瓣','驾驶室'],0,i=>{scene=i;update()});
  group('rates',['10%','20%','34%'],0,i=>{rate=i;update()});
 }
 group('limits',['0 dB','0.3 dB','1.5 dB'],1,i=>{tol=[0,.3,1.5][i];update()});
 function update(){
  const rec=nine?DATA.experiments[scene*3+rate]:DATA.main;
  const a=rec.rows[0],best=rec.rows.filter(r=>r.bytes<=rec.limit&&r.outside>=a.outside-tol-1e-8)
   .sort((x,y)=>y.inside-x.inside||x.bytes-y.bytes)[0];
  chosen=best.key;const fmt=heat?'heat':'crop';
  $('left').onload=()=>{$('stage').style.setProperty('--ratio',$('left').naturalWidth/$('left').naturalHeight)};
  draw(a[fmt],'普通压缩',best===a?'沿用基准':best.key==='100'?'全区优先':'补回 '+best.key+'% 档');
  $('right').src=best[fmt];
  action(heat?'恢复画面':'误差 ×5',()=>{heat=!heat;update()});
  numbers([['框内 PSNR / ΔdB',delta(best.inside-a.inside)],['框外 PSNR / ΔdB',delta(best.outside-a.outside)],['文件 / 字节',num(best.bytes)]]);
  $('detail').textContent='上限 '+num(rec.limit)+' 字节。'+(best===a?'没有更好的合规候选。试着放宽背景限制。':heat?'误差越亮，偏离原始渲染越多。':'在符合两项限制的预编码方案中，选择框内 PSNR 最高的一个。')+(nine?'':' 可切换「九组」查看独立实验。');
 }
 update();
}
function scrub(kind){
 const range=[0,24,47,16,2,1000][kind],initial=[0,12,15,8,0,300][kind];
 let alt=0,last=-1,paused=false;
 $('controls').innerHTML='<input id="seek" aria-label="画面进度" type="range" min="0" max="'+range+'" value="'+initial+'"><div id="switch" class="group"></div><div id="nums" class="numbers"></div>';
 const bar=$('seek');
 const frames=['左右拖动切换视角','拖动进度观察点数','拖动观察前后景','切换压缩预算','拖动模拟传输进度'];
 $('hintText').textContent=frames[kind-1];
 function update(){
  const k=+bar.value;$('drag').value=k;
  if(kind===1){
   draw(DATA.views[alt][k],alt?'工程车':'盆栽',(k-12)+'°');
   $('nums').hidden=true;
   $('detail').textContent='每个场景有 25 个预渲染角度。拖动时，手机按手指位置切换画面，无需连接渲染服务。';
  }else if(kind===2){
   const [n,img]=DATA.growth[k];
   draw(img,'盆栽',k+1+' / 48');
   numbers([['高斯点数',num(n)],['占完整模型',(100*n/DATA.growth.at(-1)[0]).toFixed(1)+'%']]);
   $('detail').textContent='这里按点数逐步展示已有模型。滑杆位置不代表训练迭代次数。';
  }else if(kind===3){
   draw(DATA.phone[alt===2?k+2:alt],['原图','估计深度','单图视差'][alt],alt===2?(k-8)+'°':'项目样例');
   $('nums').hidden=true;
   $('detail').textContent='深度估计让近处和远处产生不同位移。单张图无法还原物体背面。此页只播放样例，不采集照片。';
  }else if(kind===4){
   const r=DATA.budget[k];
   draw(alt?r.map:r.rgb,'压缩预算',r.size+' MiB');
   numbers([['实际字节',num(r.bytes)],['保留点数',num(r.points)]]);
   $('detail').textContent=alt?'绿色保留，红色舍弃。':'预算是上限，两个不同预算可能对应同一份文件。';
   [...$('switch').children].forEach((b,i)=>b.classList.toggle('on',k===i));
  }else{
   const total=DATA.layers[2].bytes,got=total*k/1000,layer=DATA.layers.filter(r=>r.bytes<=got).pop(),bps=[300,500,1024][alt]*1024;
   $('left').hidden=!layer;
   draw((layer||DATA.layers[0]).image,'分层加载',layer?'已到达第 '+(DATA.layers.indexOf(layer)+1)+' 层':'等待首层');
   numbers([['当前进度',(k/10).toFixed(0)+'%'],['分层首图',(DATA.layers[0].bytes/bps).toFixed(2)+' s'],['等整包',(total/bps).toFixed(2)+' s']]);
   $('detail').textContent='依据真实码流各层累计字节模拟。'+(k<1000?'等待完整文件的方案仍未显示。':'两种方案都已收到完整文件。')+' 未计入网络延迟和解码耗时。';
  }
 }
 function stop(){cancelAnimationFrame(timer);timer=0;action('▶ 播放',start)}
 function start(){
  if(timer)return stop();
  if(kind===3&&alt!==2)$('switch').children[2].click();
  const start=+bar.value>=range||!paused?0:+bar.value/range;paused=false;const t=performance.now();
  const duration=kind===5?DATA.layers[2].bytes/([300,500,1024][alt]*1024)*1000:kind===2?5200:3700;
  function step(now){
   const x=Math.min(1,start+(now-t)/duration);
   const k=Math.round(range*x);
   if(k!==last){bar.value=k;update();last=k}
   if(x<1)timer=requestAnimationFrame(step);else stop();
  }
  last=-1;timer=requestAnimationFrame(step);action('暂停',()=>{paused=true;stop()});
 }
 if(kind!==2)group('switch',[[],['盆栽','工程车'],[],['原图','深度','视差'],['0.5 MiB','1 MiB','1.5 MiB'],['300 KiB/s','500 KiB/s','1 MiB/s']][kind],kind===3?2:0,i=>{
  if(kind===4)bar.value=i;else {stop();alt=i}update();
 });
 if(kind===4){const toggle=()=>{alt=1-alt;update();action(alt?'看原色':'看剪枝',toggle)};action('看剪枝',toggle)}
 else stop();
 if(kind===3)alt=2;
 bar.oninput=()=>{paused=true;if(kind!==4)stop();if(kind===3&&alt!==2)$('switch').children[2].click();update()};
 $('drag').max=range;$('drag').value=bar.value;
 $('drag').oninput=()=>{bar.value=$('drag').value;bar.oninput()};
 update();
}

let chosen='35',view,selected=0,tool=0,box,started,playing,noticeTimer,loaded=false,session=0,dots=false;
const scenes=['bonsai_hd','dozer_hd','poster_hd'],sceneLabels=['盆栽','工程车','海报'],thumbs=['bonsai_hd-8','dozer_hd-1','poster_hd-9'];
function toast(s){clearTimeout(noticeTimer);$('toast').hidden=false;$('toast').textContent=s;noticeTimer=setTimeout(()=>$('toast').hidden=true,2300)}
function perform(op){
 if(op==='pin'||op==='crop'||op==='erase'){
  if(!box)return toast('先在画面上拖出矩形');
 }
 const err=view?.edit(op,box);
 if(err)return toast(err);
 if(['crop','erase','restore','undo','redo'].includes(op))hideBox();
 if(op==='save')toast('已记录当前机位');
}
function status(n,ready,a){
 if(current!==-1)return;
 loaded=ready;$('cover').hidden=true;
 $('mode').textContent=(view.software?'点云预览':dots?'三维点云':'3D Gaussian Splatting');
 $('l').textContent=ready?'':'细节加载中';
 $('pos').textContent=(a.yaw*180/Math.PI).toFixed(1)+'°  /  '+a.zoom.toFixed(2)+'×';
 $('stats').innerHTML=[['相机前方点数',num(n)],['水平角',(a.yaw*180/Math.PI).toFixed(1)+'°'],['缩放',a.zoom.toFixed(2)+'×']].map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
 $('pins').innerHTML=a.pins.map((p,i)=>p&&p[2]>.1?'<i style="left:'+100*p[0]+'%;top:'+100*p[1]+'%">'+(i+1)+'</i>':'').join('');
 playing=a.playing;$('orbit').textContent=playing?'停止运镜':a.poses>1?'回放机位':'自动运镜';
 if($('undo')){$('undo').disabled=!a.index;$('redo').disabled=!a.redo}
 if($('save'))$('save').textContent='记录机位 '+a.poses+'/8';
}
function hideBox(){$('box').hidden=true;box=started=null}
function setTool(i){
 tool=i;hideBox();view?.stop();view?.repaint();
 $('overlay').className=i?'active':'';
 $('hintText').textContent=['拖动旋转 · 双指或滚轮缩放','拖框后保留或删除框内的点','轻触加标记 · 切回旋转可换机位'][i];
 $('subtools').innerHTML=i===1?'<div class="group"><button class="primary" id="crop">只留框内</button><button id="erase">删除框内</button></div><div class="group"><button id="undo">撤销</button><button id="redo">重做</button><button id="restore">还原模型</button></div><p>按当前视角选取所有深度的点。切换场景会清空编辑。</p>':i===2?'<div class="group"><button id="save">记录机位</button><button id="clean">清空记录</button></div><p>标记跟随三维点。切回旋转，换角度再记录一个机位，即可回放。</p>':'';
 for(const b of $('subtools').querySelectorAll('button'))b.onclick=()=>perform(b.id)
}
const overlay=$('overlay');
function uv(e){
 const r=overlay.getBoundingClientRect(),clamp=x=>Math.max(0,Math.min(1,x));
 return [clamp((e.clientX-r.left)/r.width),clamp((e.clientY-r.top)/r.height)]
}
overlay.onpointerdown=e=>{
 if(!tool||!e.isPrimary)return;
 if(playing){view.stop();view.repaint()}
 hideBox();overlay.setPointerCapture(e.pointerId);started=uv(e)
};
overlay.onpointermove=e=>{
 if(!started||tool!==1||!e.isPrimary)return;
 const [a,b]=started,[x,y]=uv(e);
 box=[Math.min(a,x),Math.min(b,y),Math.max(a,x),Math.max(b,y)];
 $('box').hidden=false;
 $('box').style.cssText='left:'+box[0]*100+'%;top:'+box[1]*100+'%;width:'+Math.abs(a-x)*100+'%;height:'+Math.abs(b-y)*100+'%';
};
overlay.onpointerup=e=>{
 if(!started||!e.isPrimary)return;
 if(tool===2){box=uv(e);perform('pin')}
 else {overlay.onpointermove(e);if(!box||box[2]-box[0]<.01||box[3]-box[1]<.01)hideBox()}
 started=null
};
overlay.onpointercancel=hideBox;
function fallback(){
 $('cover').hidden=false;$('mode').textContent='静态预览';$('l').textContent='';$('hintText').textContent='三维加载失败，请切换场景重试';
 $('stats').innerHTML='<button id="offline">浏览预渲染视角</button>';$('offline').onclick=()=>openTab(1)
}
async function loadModel(i){
 const id=++session;selected=i;loaded=false;
 const sid=scenes[i],meta=sceneData[sid];
 $('work').classList.toggle('tall',i===2);
 $('world').style.setProperty('--ratio',meta.width/meta.height);
 $('sceneNo').textContent='0'+(i+1)+' / 03';
 $('name').textContent=sceneLabels[i]+' · '+['Bonsai','Dozer','Poster'][i];
 $('mode').textContent='载入三维模型';$('l').textContent='';$('r').textContent='';$('pos').textContent='';
 $('cover').src='media/'+thumbs[i]+'.jpg';$('cover').hidden=false;
 $('stats').textContent='正在载入首批高斯点…';$('pins').replaceChildren();
 $('density').value=100;$('amount').value='100%';
 group('tools',['旋转','框选编辑','标记运镜'],0,setTool);setTool(0);
 try{
  view??=makeViewer($('canvas'),status,fallback);
  view.density(100);view.dots(false);dots=false;$('dots').classList.remove('on');
  $('dots').disabled=view.software;$('dots').textContent=view.software?'点云预览':'点云模式';
  await view.load(sid)
 }catch(e){if(id===session&&e.name!=='AbortError')fallback()}
}
$('density').oninput=e=>{view?.density(+e.target.value);$('amount').value=e.target.value+'%'};
$('dots').onclick=()=>{dots=!dots;view?.dots(dots);$('dots').classList.toggle('on',dots)};
$('home').onclick=()=>{view?.reset();hideBox()};
$('orbit').onclick=()=>{hideBox();if(playing){view.stop();view.repaint()}else perform('play')};
$('feature').onclick=()=>openTab(0);
$('expand').onclick=()=>{document.body.classList.toggle('big');view?.repaint()};
document.addEventListener('keydown',e=>{if(e.key==='Escape'){document.body.classList.remove('big');view?.repaint()}});
new ResizeObserver(()=>view?.repaint()).observe($('canvas'));
group('scenes',sceneLabels,0,loadModel);
Array.from($('scenes').children).forEach((b,i)=>b.innerHTML='<img alt="" src="media/'+thumbs[i]+'.jpg"><span>'+sceneLabels[i]+'</span>');


const groups=[[-1],[0,7,8],[1,2,3],[4,5],[6]];
const navNames=['三维工作台','局部保护','重建观察','压缩传输','九组实验'];
const options=['文字对照','多角度','逐步显现','单图视差','压缩预算','传输比赛','九组实验','点的去留','机位复查'];
titles.push('点留在了哪里？','换个机位，还能看清吗？');
desc.push('切换补回档位，比较选区内保留的高斯点。','同一份压缩文件，在三个机位重新渲染。');
function review(kind){
 let j=Math.max(0,DATA.main.rows.findIndex(x=>x.key===chosen)),idx=9,style=kind===7?1:0;
 $('stage').className='pair';$('stage').style.setProperty('--ratio',270/480);
 $('right').hidden=false;$('drag').value=45;
 $('drag').oninput=()=>{
  const v=+$('drag').value;
  $('stage').style.setProperty('--x',v+'%');
  $('split').hidden=v===0||v===100;
  $('l').hidden=v===0;$('r').hidden=v===100;
  if($('comparison'))Array.from($('comparison').children).forEach((b,i)=>b.classList.toggle('on',i===(v===0?2:v===100?0:1)))
 };$('drag').oninput();
 $('controls').innerHTML='<div class="line">补回档位<div class="group" id="choice"></div></div><div class="group" id="pose"></div><div class="group" id="render"></div><div class="numbers" id="nums"></div><div class="group"><a download id="file"></a></div>';
 function update(){
  const row=DATA.main.rows[j],pt=DATA.points[j],key=row.key;
  const path=k=>'media/'+k+'-'+idx+'-'+['rgb','prune_map','error_heatmap','before'][style]+'.jpg';
  draw(path('edge'),'普通压缩',j?'补回 '+key+'% 档':'普通压缩');$('right').src=path(key);
  $('hintText').textContent='拖动分界线 · 左侧为普通压缩';
  numbers([['框内保留',num(pt.selected_kept)],['总点数',num(pt.kept)],['文件 / 字节',num(row.bytes)]]);
  $('detail').textContent=['观察文字轮廓与背景。点数统计对应原选区，机位 9 用于选择方案。','绿色保留，红色舍弃，黄色标出选区。统计来自机位 9 的原选区。','亮部表示误差较大。切换机位可以检查局部保护对其他视角的影响。'][style];
  $('file').href='media/poster-'+key+'.mesongs';$('file').textContent='下载当前码流 · '+(row.bytes/1024).toFixed(1)+' KiB';
 }
 group('choice',['基准','5%','15%','35%','100%'],j,i=>{j=i;chosen=DATA.main.rows[i].key;update()});
 group('pose',['机位 8','机位 9','机位 10'],1,i=>{idx=i+8;update()});
 group('render',['渲染','剪枝图','误差图'],style,i=>{style=i;update()});
 action('重置对照',()=>{chosen='35';review(kind)});update()
}
function openTab(i){
 cancelAnimationFrame(timer);timer=0;view?.stop();current=i;
 $('l').hidden=$('r').hidden=$('split').hidden=false;
 $('toast').hidden=true;document.body.classList.remove('big');
 const g=groups.findIndex(x=>x.includes(i));
 Array.from($('nav').children).forEach((b,n)=>b.classList.toggle('on',n===g));
 $('world').hidden=$('modelPanel').hidden=i!==-1;
 $('stage').hidden=$('lab').hidden=i===-1;
 $('work').classList.toggle('tall',[7,8].includes(i));
 window.scrollTo(0,0);
 if(i===-1){
  if(loaded){$('name').textContent=sceneLabels[selected]+' · '+['Bonsai','Dozer','Poster'][selected];$('work').classList.toggle('tall',selected===2);$('r').textContent='';$('tools').children[tool].click();view.repaint()}
  else loadModel(selected);
  return
 }
 $('title').textContent=titles[i];$('desc').textContent=desc[i];$('name').textContent=options[i];
 $('mode').textContent=i===5?'码流模拟':'预渲染实验';$('pos').textContent='';
 $('stage').className=i===0||i===6?'pair':i===3?'phone':'';
 $('stage').removeAttribute('style');$('left').onload=null;
 $('left').hidden=false;$('right').hidden=true;$('drag').max=100;
 $('sections').hidden=groups[g].length===1;
 group('sections',groups[g].map(k=>options[k]),groups[g].indexOf(i),n=>openTab(groups[g][n]));
 const route=[0,7,8,6,1,2,3,4,5,-1],next=route[route.indexOf(i)+1];
 $('next').textContent=next===-1?'回到工作台':options[next];$('next').onclick=()=>openTab(next);
 if(i===0||i===6)pair(i);else if(i>=7)review(i);else scrub(i);
}
$('lab').insertAdjacentHTML('afterbegin','<div class="group" id="sections"></div>');
group('nav',navNames,0,g=>openTab(groups[g][0]));
function fitNav(){
 const labels=window.innerWidth<370?['工作台','局部保护','重建','压缩','九组实验']:navNames;
 Array.from($('nav').children).forEach((b,i)=>b.textContent=labels[i]);
}
fitNav();window.addEventListener('resize',fitNav);
openTab(-1);

