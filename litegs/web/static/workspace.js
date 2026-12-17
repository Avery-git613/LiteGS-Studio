// A single scene and camera stay active across editing, compression and export.
let layout='split', adaptive=true, locked=false, cursor=[.5,.35], magnification=4;
const tabAt=i=>document.querySelectorAll('.tab-btn')[i].click();
$('compressPanel').append($('pane-compress').firstElementChild);
document.body.dataset.tab='viewer';
function setExperiment(enabled){
 adaptive=enabled;
 $('adaptiveMode').classList.toggle('chosen',enabled);
 $('simpleMode').classList.toggle('chosen',!enabled);
 $('toleranceRow').hidden=!enabled;
 $('rateName').textContent=enabled?'基准保留率':'保留率';
}
function setLayout(mode){
 stopSweep();
 if(mode==='pair')setTool('orbit',$('tool-orbit'));
 layout=mode;
 $('curtainBox').dataset.layout=mode;
 [...$('compareModes').children].forEach((el,i)=>el.classList.toggle('chosen',['a','split','pair','b'][i]===mode));
 $('lblLeft').style.visibility=$('lblRight').style.visibility='visible';
 updateCurtainLayout();
}
function invalidateEdit(){
 trialData=null;
 $('lastTrial').hidden=true;
 for(const id of ['channelBars','compResultBox','exportResultBox','ablationResult'])$(id).replaceChildren();
 $('ablationImg').style.display='none';
 $('ilpPlanBox').textContent='运行压缩后查看位宽和通道用量。';
 clearInterval(pkTimer);
 for(const s of ['Left','Right']){
   $('pk'+s+'Img').style.display='none'; $('pk'+s+'Bar').style.width='0%';
   $('pk'+s+'Wait').style.display='block'; $('pk'+s+'Pct').textContent='就绪';
 }
 $('pkChartBox').textContent='运行后查看实测数据';
}
async function historyStep(dir){
 if($(dir+'Btn').disabled)return;
 const scene_id=activeId;
 await api('/api/edit/history/'+dir,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scene_id})});
 if(scene_id!==activeId)return;
 invalidateEdit();
 await refreshScenesKeepActive();
}
function prepareScene(sc){
 names.orig=sc.undo?'编辑后':'底稿';
 $('undoBtn').disabled=!sc.undo; $('redoBtn').disabled=!sc.redo;
 $('ftStepsSel').hidden=$('ftStepsSel').disabled=!sc.num_test_views;
 document.querySelector('label[for=ftStepsSel]').hidden=!sc.num_test_views;
 $('btnRunAblation').closest('.card').hidden=!sc.num_test_views;
 if(activeId!==sc.scene_id){
   $('film').replaceChildren();
   $('ftStepsSel').value=sc.num_test_views?'150':'0';
   setLayout('split');
   if(locked)freezeDetail();
   const box=presets[sc.scene_id]?.[2];
   cursor=box?[(box[0]+box[2])/2,(box[1]+box[3])/2]:[.5,.5];
   if(sc.num_test_views)loadFilm(sc.scene_id);
 }
}
async function loadFilm(id){
 const frames=await api('/api/frames/'+encodeURIComponent(id)).then(r=>r.json());
 if(activeId!==id)return;
 frames.forEach((data,i)=>{
  const b=document.createElement('button');
  b.title='拍摄参考图 · 机位 '+i;
  const img=document.createElement('img');img.src='data:image/jpeg;base64,'+data;img.alt='';
  const index=document.createElement('span');index.textContent=String(i).padStart(2,'0');
  b.append(img,index);
  b.onclick=()=>{$('viewIdxSlider').value=i;onPresetViewChange()};
  $('film').append(b);
 });
 markView();
}
function markView(){
 const tray=$('film'),b=tray.children[viewIdx];
 if(!b||b.classList.contains('chosen'))return;
 tray.querySelector('.chosen')?.classList.remove('chosen');
 b.classList.add('chosen');
 tray.scrollLeft=b.offsetLeft-(tray.clientWidth-b.offsetWidth)/2;
}
function syncView(sc,b){
 markView();
 $('getStream').disabled=!b?.encoded;
 $('pointReadout').textContent=b?'B　'+b.num_gaussians.toLocaleString()+' 点':'';
 $('leftSize').title=$('rightSize').title=sc.undo?'编辑底稿的体积为估算值':'1 MB = 1,048,576 字节';
}
let deliveryRequest=0;
async function updateDelivery(){
 const sc=getCurScene();
 if(!sc)return;
 const id=++deliveryRequest;
 $('deliverPreview').hidden=true;
 $('exportResultBox').replaceChildren();
 const v=sc.variants.find(item=>item.variant_id===$('rightVarSel').value);
 if(!v)return;
 $('deliverMeta').textContent=v.num_gaussians.toLocaleString()+' 点　'+(sc.undo&&v.variant_id==='orig'?'约 ':'')+v.disk_mb.toFixed(3)+' MB';
 $('deliveryVersion').replaceChildren(...getCurScene().variants.map(v=>new Option(names[v.variant_id]||v.label,v.variant_id)));
 $('deliveryVersion').value=$('rightVarSel').value;
 $('deliverStream').disabled=!getCurScene().variants.find(v=>v.variant_id===$('deliveryVersion').value)?.encoded;
 const data=await api('/api/render',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({...pose(),left_variant:v.variant_id,right_variant:v.variant_id,render_mode:'rgb',highlight_roi:false})}).then(r=>r.json());
 if(id!==deliveryRequest)return;
 $('deliverPreview').src='data:image/jpeg;base64,'+data.right_b64;
 $('deliverPreview').hidden=false;
}
function saveModel(fmt){
 const b=$('rightVarSel').value;
 const a=document.createElement('a');
 a.href='/api/model/'+encodeURIComponent(activeId)+'/'+encodeURIComponent(b)+'/'+fmt;
 a.download=activeId+'-'+b+'.'+fmt;
 a.click();
}
function freezeDetail(){
 locked=!locked; $('freeze').textContent=locked?'已固定':'跟随';
 $('freeze').classList.toggle('chosen',locked);
}
function lenses(){
 for(const [img,canvas] of [[$('imgLeft'),$('lensA')],[$('imgRight'),$('lensB')]]){
  if(!img.complete||!img.naturalWidth)continue;
  const w=img.naturalWidth,h=img.naturalHeight;
  const cx=Math.min(w-1,Math.floor(cursor[0]*w)), cy=Math.min(h-1,Math.floor(cursor[1]*h));
  const sw=Math.min(w,Math.round(144/magnification)),sh=Math.min(h,Math.round(94/magnification));
  const ctx=canvas.getContext('2d');ctx.imageSmoothingEnabled=magnification<=2;
  ctx.drawImage(img,Math.max(0,Math.min(w-sw,cx-sw/2)),Math.max(0,Math.min(h-sh,cy-sh/2)),sw,sh,0,0,320,210);
  $('xy').textContent=cx+' , '+cy+' px';
 }
}
$('imgLeft').onload=$('imgRight').onload=lenses;
$('curtainBox').addEventListener('pointermove',e=>{
 if(locked||dragState)return;
 const rect=$('curtainBox').getBoundingClientRect();
 const u=(e.clientX-rect.left)/rect.width;
 cursor=[layout==='pair'?(u*2)%1:u,(e.clientY-rect.top)/rect.height];lenses();
});
for(const b of $('lensZoom').children)b.onclick=()=>{
 $('lensZoom').querySelector('.chosen').classList.remove('chosen');b.classList.add('chosen');
 magnification=parseInt(b.textContent);lenses();
};
window.addEventListener('keydown',e=>{
 if(e.target.matches('input,select,textarea')||$('trial').open||$('formation').open||!$('pane-viewer').classList.contains('active'))return;
 if(!inClass()&&e.ctrlKey&&['z','y'].includes(e.key)){e.preventDefault();historyStep(e.key==='z'?'undo':'redo')}
 if(e.code==='Space'&&!e.repeat&&!$('detail').hidden){e.preventDefault();freezeDetail()}
 if(['ArrowLeft','ArrowRight'].includes(e.key)){
  e.preventDefault();$('viewIdxSlider').value=viewIdx+(e.key==='ArrowLeft'?-1:1);onPresetViewChange();
 }
});
async function runAdaptive(params){
 const dialog=$('trial');
 dialog.classList.add('loading');dialog.showModal();
 $('trialResult').innerHTML='<h2>测量选区与背景误差</h2><p>正在编码基准和候选模型。每次都从文件解码，按实际字节和背景损失筛选。</p><progress></progress>';
 try{
  const d=await api('/api/refine',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({...params,tolerance:inClass() ? .3 : +$('tolerance').value,interactive:true})}).then(r=>r.json());
  if(activeId!==params.scene_id){dialog.close();return}
  const sc=getCurScene();
  for(const [idx,row] of [d.choices[0],d.choices.at(-1),d.choices.find(r=>r.key===d.selected)].entries()){
   const id=['rate_a','rate_b','rate_c'][idx];
   sc.variants=sc.variants.filter(v=>v.variant_id!==id);
   sc.variants.push({variant_id:id,encoded:true,disk_mb:row.bytes/1048576,ratio:sc.orig_mb*1048576/row.bytes,num_gaussians:row.kept});
   for(const s of [$('leftVarSel'),$('rightVarSel')]){
     if(![...s.options].some(o=>o.value===id))s.add(new Option(names[id],id));
   }
  }
  trialData=d; $('lastTrial').hidden=false;
  $('tolerance').value=d.params.tolerance;
  $('tolerance').oninput();
  if(dialog.open)showAdaptive();else requestRender();
 }catch(err){dialog.close();toast(err.message)}
 finally{dialog.classList.remove('loading')}
}
function showAdaptive(){
 const d=trialData,a=d.choices[0],hard=d.choices.at(-1);
 const delta=n=>(n>0?'+':'')+n.toFixed(2);
 const label=k=>k==='edge'?'边缘基准':k==='100'?'全区优先':'补回 '+k+'%';
 const hasMap=!!(d.trial_id && a.allocation);
 // Cover all feasible candidates, while keeping the common 0–1 dB range easy to drag.
 const losses=d.choices.filter(r=>r.bytes<=d.limit).map(r=>a.outside_db-r.outside_db);
 const tolMax=inClass()?Math.min(3,Math.max(1,d.params.tolerance,Math.ceil(Math.max(...losses)*10)/10)):3;
 let heat=false, mode=hasMap?'flow':'table';
 $('trialResult').innerHTML=`
  <h2 id="roiScore"></h2>
  <p id="roiChoice"></p>
  <div class="roiControls">
   <div class="segments" id="roiTabs">
    <button data-panel="flow" ${hasMap?'':'hidden'}>资源去向</button>
    <button data-panel="table">画质与数据</button>
    <button data-panel="zoom" id="expandCrop">放大对照</button>
   </div>
   <label class="liveTol" title="相对基准，允许框外画质最多下降多少。只在已有候选里选择。" ${hasMap?'':'hidden'}>背景容差
    <input id="liveTolerance" aria-label="实时背景容差" type="range" min="0" max="${tolMax}" step=".01" value="${d.params.tolerance}">
    <output id="liveTolValue" for="liveTolerance">${d.params.tolerance.toFixed(2)} dB</output>
   </label>
  </div>
  <div id="allocationStage"></div>
  <div class="crops four" hidden></div>
  <div class="row" id="cropActions" hidden>
   <button id="heatSwitch">相对底稿的误差 ×5</button>
   <button class="online" onclick="applyAdaptive('rate_b')">与全区优先对比 ↗</button>
  </div>
  <section id="zoomStage" hidden>
    <div class="row"><b>边缘基准</b><span>拖动分隔线</span><b class="classOnly" id="zoomName"></b><select aria-label="卷帘右侧方案" id="zoomOption"></select></div>
    <div id="zoomCrop"><img alt="基准"><img alt="候选"><i>‹ ›</i><input aria-label="分隔线位置" type="range" min="0" max="100" value="50"></div>
  </section>
  <table id="metrics" hidden><thead><tr><th>方案</th><th>字节</th><th>框内 dB</th><th>框外 dB</th><th>整图 dB</th><th>其他机位 dB</th></tr></thead>
  <tbody></tbody></table>
  <p id="roiNote"></p>`;
 $('metrics').classList.toggle('noTests',!d.test_views.length);
 const crop=$('zoomCrop'),opts=$('zoomOption'),slider=crop.querySelector('input');
 const options=[...d.choices,{key:'source',crop:d.ref_crop}];
 const four=document.querySelector('#trial .four');
 const draw=()=>{
   const item=options[opts.selectedIndex];
   const fmt=heat?'heat':'crop';
   crop.children[0].src='data:image/png;base64,'+a[fmt];
   crop.children[1].src='data:image/png;base64,'+(item[fmt]||item.crop);
   crop.style.setProperty('--cut',slider.value+'%');
 };
 function refresh(){
   const best=d.choices.find(r=>r.key===d.selected);
   $('roiScore').innerHTML=`框内 ${delta(best.inside_db-a.inside_db)} dB　<span>框外 ${delta(best.outside_db-a.outside_db)} dB</span>`;
   $('roiChoice').textContent=`机位 ${d.params.view_idx}　基准保留 ${Math.round(d.params.fraction*100)}%　上限 ${d.limit.toLocaleString()} 字节　选用${label(best.key)}`;
   const note=mode==='table'?
      `补回比例按选区内缺失且有误差贡献的 ${d.missing_visible.toLocaleString()} 个点计算。${d.test_views.length?'其他机位只列已测的照片结果。':''}`:
      best===a?'当前保留基准。向右拖动可放宽框外画质限制。':
      d.choices.every(r=>r.eligible || r.bytes>d.limit)?'所有符合体积上限的候选都已参与比较，再向右拖动不会换档。':
      '背景容差决定框外最多能损失多少画质，系统在达标方案中选出框内最清晰的一档。';
   $('roiNote').textContent='画质以同机位底稿为参照。'+note;
   const chosen=mode==='flow';
   for(const b of $('roiTabs').children)b.classList.toggle('chosen',b.dataset.panel===mode);
   $('allocationStage').hidden=!chosen;
   $('cropActions').hidden=chosen || inClass();
   $('zoomStage').hidden=mode!=='zoom';
   $('metrics').hidden=four.hidden=mode!=='table';
   if(chosen){
     paintAllocation($('allocationStage'),best.allocation,d.params.box_norm,a,best);
   }else if(mode==='table'){
     four.innerHTML=[{crop:d.ref_crop},a,hard,best].map((r,i)=>'<figure><img src="data:image/png;base64,'+(heat&&r.heat||r.crop)+'"><figcaption>'+['未压缩','边缘基准','全区优先','筛选结果'][i]+'</figcaption></figure>').join('');
     $('metrics').querySelector('tbody').innerHTML=d.choices.map(r=>'<tr class="'+(r===best?'winner':'')+'"><td>'+label(r.key)+(r===best?' ✓':!r.eligible?(r.bytes>d.limit?' 体积超限':' 框外超限'):'')+'</td><td>'+r.bytes.toLocaleString()+'</td><td>'+r.inside_db.toFixed(2)+'</td><td>'+r.outside_db.toFixed(2)+'</td><td>'+r.full_db.toFixed(2)+'</td><td>'+(r.test_db?.toFixed(2)??'—')+'</td></tr>').join('');
   }else{
     opts.hidden=inClass();
     $('zoomName').textContent='筛选结果 · '+label(best.key);
     opts.replaceChildren(...options.map(r=>new Option(r.key==='source'?'未压缩':label(r.key)+(r===best?' ✓':''),r.key)));
     opts.value=best.key;
     draw();
   }
 }
 for(const b of $('roiTabs').children)b.onclick=()=>{
   mode=b.dataset.panel;heat=false;$('heatSwitch').textContent='相对底稿的误差 ×5';refresh();
 };
 opts.onchange=slider.oninput=draw;
 $('heatSwitch').onclick=()=>{
   heat=!heat;
   if(mode==='zoom')draw();else refresh();
   $('heatSwitch').textContent=heat?'查看原色':'相对底稿的误差 ×5';
 };
 if(hasMap)bindTolerance(d,refresh);
 refresh();
 if(!$('trial').open)$('trial').showModal();
}
function applyAdaptive(left='rate_a'){
 $('trial').close();tabAt(0);restorePose(trialData.params);
 $('leftVarSel').value=left;$('rightVarSel').value='rate_c';
 const [x,y,u,v]=trialData.params.box_norm;cursor=[(x+u)/2,(y+v)/2];
 if(!locked)freezeDetail();
 if(highlight)toggleRoi();
 curtainRatio=(x+u)/2;
 setLayout(inClass()?'split':'pair');setRenderMode('rgb',document.querySelector('[data-mode=rgb]'));
}

// Closing a trial with Esc or × also updates the viewport's available versions.
$('trial').addEventListener('close',()=>{if(!rendering)requestRender()});


let sourceChosen=false, sampleCache, sourceUrls=[];
function openInput(title){
 sourceUrls.forEach(url=>URL.revokeObjectURL(url));
 sourceUrls=[];
 $('inputHeader').textContent=title;
 $('sourceVideo').pause();
 $('sourceVideo').removeAttribute('src');
 $('inputStrip').replaceChildren();
 for(const id of ['sourceImg','sourceVideo','sourcePrompt','createPreviewWrap'])$(id).hidden=true;
 for(const id of ['inputHeader','inputStage','inputStrip'])$(id).hidden=false;
}
function showFrames(images){
 $('sourceImg').hidden=false;
 images.forEach((src,i)=>{
  const btn=document.createElement('button');
  btn.title='预览第 '+(i+1)+' 张';
  const img=new Image();img.src=src;img.alt=String(i+1);
  btn.append(img);
  btn.onclick=()=>{
    $('sourceImg').src=src;
    $('inputStrip').querySelector('.chosen')?.classList.remove('chosen');
    btn.classList.add('chosen');
  };
  $('inputStrip').append(btn);
  if(i===0)btn.click();
 });
}
async function sampleFrames(){
 if($('runSample').disabled)return;
 sampleCache??=await api('/api/sample_frames').then(r=>r.json());
 if(sourceChosen||!sampleCache.length)return;
 openInput('内置样例　/　环绕视频取帧');
 showFrames(sampleCache.map(s=>'data:image/jpeg;base64,'+s));
}
function previewInput(input){
 const files=Array.from(input.files);
 if(!files.length)return;
 sourceChosen=true;
 openInput(files.length===1?files[0].name:'多视角照片　/　'+files.length+' 张');
 $('createStatus').textContent='素材已选择。确认重建设置后，点击对应的导入或重建按钮。';
 $('createProgBar').style.width='0%';
 $('createPsnrSvg').replaceChildren();
 if(input.id==='plyInput'){
  $('sourcePrompt').hidden=false;
  $('sourcePrompt').textContent=(files[0].size/1048576).toFixed(2)+' MB　导入后可在编辑区查看三维模型';
 }else{
  sourceUrls=files.map(f=>URL.createObjectURL(f));
  if(input.id==='vidInput'){
   $('sourceVideo').hidden=false;
   $('sourceVideo').src=sourceUrls[0];
  }else showFrames(sourceUrls);
 }
}
for(const id of ['sourceImg','sourceVideo'])$(id).onerror=()=>toast('浏览器无法预览该素材，请检查格式或直接尝试导入。');
for(const id of ['photosInput','vidInput','plyInput'])$(id).onchange=()=>previewInput($(id));
$('pane-creator').ondragover=e=>e.preventDefault();
$('pane-creator').ondrop=e=>{
 e.preventDefault();
 const files=e.dataTransfer.files;
 if(!files.length)return;
 const f=files[0];
 const input=/\.ply$/i.test(f.name)?$('plyInput'):f.type.startsWith('video/')||/\.(mp4|mov|webm)$/i.test(f.name)?$('vidInput'):$('photosInput');
 if(input.multiple&&!Array.from(files).every(img=>img.type.startsWith('image/')||/\.heic$/i.test(img.name)))return toast('请拖入照片、单个视频或 PLY 文件');
 if(!input.multiple&&files.length>1)return toast('一次只能上传一个视频或一个 PLY 文件');
 input.files=files;
 previewInput(input);
};
