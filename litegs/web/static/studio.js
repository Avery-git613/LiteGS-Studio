const $ = id => document.getElementById(id);
const paths = {
 cube:'M12 2 3 7v10l9 5 9-5V7L12 2Zm0 20V12L3 7m9 5 9-5M7.5 4.5l9 5',
 cam:'M3 5h12v14H3zM15 10l6-4v12l-6-4',
 sliders:'M3 6h5m4 0h9M3 18h10m4 0h4M3 12h12m4 0h2M8 4v4m9 2v4m-2 2v4',
 chart:'M3 3v18h18M6 15l5-6 4 3 6-8',
 phone:'M7 2h10q2 0 2 2v16q0 2-2 2H7q-2 0-2-2V4q0-2 2-2Zm4 17h2',
 expand:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
 swap:'M3 7h18l-4-4m4 14H3l4 4',
 box:'M8 3H3v5m0 8v5h5m8 0h5v-5m0-8V3h-5M8 8h8v8H8z',
 orbit:'M19 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0ZM5 9C-4 12 4 17 15 15s9-6 4-6',
 spark:'M10 4q1 9 8 9-7 0-8 9-1-9-8-9 7 0 8-9Zm8-3v6m-3-3h6',
 crop:'M6 2v16h16M2 6h16v16M9 15l13-13',
 erase:'M3 13 14 2l8 8-11 11H8l-5-5zM8 8l8 8m-6 5h12',
 lock:'M5 10h14v11H5zm3 0V7a4 4 0 0 1 8 0v3m-4 5v2',
 pin:'M20 10q0 5-8 12Q4 15 4 10a8 8 0 1 1 16 0ZM15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
 undo:'M3 4v6h6M4 9a9 9 0 1 1 0 7',
 split:'M9 4H3v16h6m6 0h6V4h-6M12 2v20',
 home:'M3 3h18v18H3zM8 8h8v8H8z',
 arrows:'M9 7l-5 5 5 5m6 0 5-5-5-5',
 plus:'M12 4v16M4 12h16',play:'M6 3v18l14-9z',save:'M12 2v13l-5-5m5 5 5-5M3 16v5h18v-5',
 close:'M6 6l12 12M18 6 6 18'
};
document.querySelectorAll('[data-icon]').forEach(el => el.insertAdjacentHTML('afterbegin',
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[el.dataset.icon]+'"/></svg>'));

const presets = {
 bonsai_hd: ['盆栽', 8, [.425,.21,.56,.36], '花瓣'],
 dozer_hd: ['工程车', 1, [.34,.38,.46,.53], '驾驶室'],
 poster_hd: ['海报', 9, [.25,.53,.62,.62], '文字']
};
const names = {before:'编辑前',rate_a:'边缘基准',rate_b:'全区优先',rate_c:'自适应保护',orig:'原始模型',vanilla:'MesonGS 基线',ours_full:'边缘保护',live_custom:'现场压缩',trial_a:'实验 A · 无选区',trial_b:'实验 B · 选区优先'};
let highlight = true, trialData, sweepFrame, toastTimer, activeId;
function toast(msg, ms=4500){
 clearTimeout(toastTimer);
 $('toast').hidden=false; $('toast').textContent=msg;
 toastTimer=setTimeout(()=>$('toast').hidden=true,ms);
}
async function api(url,opts){
 const response=await fetch(url,opts);
 if (!response.ok) {
   const err=await response.json().catch(()=>({}));
   throw Error(typeof err.detail==='string'?err.detail:'请求失败 · HTTP '+response.status);
 }
 return response;
}
window.addEventListener('unhandledrejection',e=>toast(e.reason?.message||'连接失败，请检查服务'));
function focusView(){
 const active=document.body.classList.toggle('focus');
  $('focusView').lastChild.textContent=active?'退出专注':'专注';
}
const inClass=()=>document.body.classList.contains('classroom');
function toggleWorkspace(){
 const simple=document.body.classList.toggle('classroom');
 $('workspaceMode').lastChild.textContent=simple?'完整工具':'课堂演示';
 if(document.body.classList.contains('focus'))focusView();
 if(simple){
   tabAt(0);
   setTool('orbit',$('tool-orbit'));
   if(layout==='a'||layout==='b')setLayout('split');
   if(!['rgb','error_heatmap'].includes(curMode))setRenderMode('rgb',document.querySelector('[data-mode=rgb]'));
 }
 if(activeId)requestRender();
}
function compareVersions(a,b){
 $('leftVarSel').value=a;
 $('rightVarSel').value=b;
 curtainRatio=.5;
 setLayout('split');
 if(a===b)setRenderMode('rgb',document.querySelector('[data-mode=rgb]'));
 else requestRender();
}
function updateComparison(sc,lv,rv,d){
 const err=d.error, zero=err && !err.visible;
 const single=!!zero || (lv===rv && !(curMode==='rgb' && highlight && d.roi_count));
 if(single){
   stopSweep();
   if(layout!=='split')setLayout('split');
 }
 $('curtainBox').classList.toggle('singleModel',single);
 $('scan').disabled=$('scan').hidden=$('compareModes').hidden=single;
 $('versions').hidden=sc.variants.length<2;
 $('detail').hidden=single && inClass();
 $('detail').querySelector('figure+figure b').textContent=err?.visible?'差异':'B';
 const quick=$('quickPairs');
 quick.hidden=!sc.variants.some(v=>v.variant_id==='rate_c');
 quick.children[0].classList.toggle('chosen',lv==='orig' && rv==='orig');
 quick.children[1].classList.toggle('chosen',lv==='orig' && rv==='rate_a');
 quick.children[2].classList.toggle('chosen',lv==='rate_a' && rv==='rate_c');
 document.querySelector('[data-mode=prune_map]').hidden=!sc.variants.some(v=>v.encoded);
 const bar=$('errorBar'), action=$('makePair');
 bar.hidden=!err;
 if(!err)return;
 bar.classList.toggle('empty',zero);
 bar.classList.toggle('tiny',zero && err.mae_255>0);
 action.hidden=true;
 if(!zero){
   const mean=err.mae_255<.01?'< 0.01':err.mae_255.toFixed(2);
   $('errorText').textContent='A 与 B 的平均像素差　'+mean+' / 255';
   return;
 }
 const msg=lv===rv?'A、B 是同一个版本，差值为 0。':err.mae_255===0?
   '这个机位下两版完全相同。':'差异低于当前显示精度。';
 $('errorText').textContent=sc.variants.length===1?'只有底稿，差值为 0。先生成压缩版再看差异。':msg+' 已显示原图。';
 const other=sc.variants.find(v=>v.variant_id==='rate_a')||sc.variants.find(v=>v.variant_id!=='orig');
 if(other && !(lv==='orig'&&rv===other.variant_id)){
   action.textContent='与底稿对比';
   action.onclick=()=>compareVersions('orig',other.variant_id);
 }else if(!$('demoTrial').hidden){
   action.textContent='运行'+presets[activeId][3]+'示例';
   action.onclick=presetTrial;
 }else{
   action.textContent='框选对照';
   action.onclick=startTrial;
 }
 action.hidden=false;
}
function swapSides(){
 const a=$('leftVarSel'), b=$('rightVarSel');
 [a.value,b.value]=[b.value,a.value]; requestRender();
}
function stopSweep(){
 cancelAnimationFrame(sweepFrame); sweepFrame=0; $('scan').classList.remove('active');
}
function sweep(){
 if($('scan').disabled)return;
 if(layout!=='split')setLayout('split');
 if(sweepFrame) {stopSweep();return;}
 const start=performance.now(), from=curtainRatio;
 $('scan').classList.add('active');
 function animate(t){
   const u=Math.min((t-start)/5000,1);
   curtainRatio=u<.25?from+(.975-from)*Math.sin(u*2*Math.PI):
     u<.75?.5+.475*Math.cos((u-.25)*2*Math.PI):.5-.475*Math.cos((u-.75)*2*Math.PI);
   updateCurtainLayout();
   if(u<1) sweepFrame=requestAnimationFrame(animate); else stopSweep();
 }
 sweepFrame=requestAnimationFrame(animate);
}
function setupScene(sc){
 const p=presets[sc.scene_id];
 prepareScene(sc);
 if(activeId!==sc.scene_id){
   const previous=SCENES.find(s=>s.scene_id===activeId);
   if(previous)previous.lastTrial=trialData;
   activeId=sc.scene_id; stopSweep();curtainRatio=.5;
   trialData=sc.lastTrial??null;
   $('lastTrial').hidden=!trialData;
   if(trialData?.choices){
     $('tolerance').value=trialData.params.tolerance;
     $('tolValue').value=trialData.params.tolerance.toFixed(2)+' dB';
   }
   $('compResultBox').replaceChildren(); $('channelBars').replaceChildren(); $('ilpPlanBox').textContent='运行压缩后查看位宽和通道用量。';
   $('exportResultBox').replaceChildren(); $('gifDrawer').style.display='none';
   $('ablationResult').replaceChildren(); $('ablationImg').style.display='none';
   clearInterval(pkTimer); $('pkChartBox').textContent='运行后查看各层字节数、传输时间与解码耗时。';
   for(const side of ['Left','Right']){
    $('pk'+side+'Img').style.display='none'; $('pk'+side+'Wait').style.display='block';
    $('pk'+side+'Pct').textContent='就绪'; $('pk'+side+'Bar').style.width='0%';
   }
 }
 $('sceneCount').textContent=String(SCENES.length).padStart(2,'0')+' SCENES';
 $('gallery').replaceChildren();
 for(const [id,[label]] of Object.entries(presets)){
   if(!SCENES.some(s=>s.scene_id===id))continue;
   const b=document.createElement('button');
   b.style.backgroundImage='linear-gradient(transparent 20%, #080c11cc),url(/static/'+id+'.jpg)';
   b.textContent=label; b.classList.toggle('chosen',sc.scene_id===id);
   b.onclick=()=>{$('sceneSel').value=id; onSceneChange()}; $('gallery').append(b);
 }
 $('demoTrial').hidden=!p || sc.base_gaussians!==sc.orig_gaussians;
 $('demoTrial').textContent=(p?.[3]||'推荐')+'示例';
 $('demoPrompt').textContent='基准只留 10% 的点。文件不变大，能让'+($('demoTrial').hidden?'选区':p[3])+'更清晰吗？';
 budgetGuide();
 $('resolution').textContent=sc.width+' × '+sc.height;
 $('gpuBadge').textContent='GPU';
 $('viewIdxSlider').value=p?.[1]||0;
 $('viewIdxSlider').disabled=(sc.num_cameras??sc.num_test_views)<2;
 $('curtainBox').style.setProperty('--ratio',sc.width/sc.height);
 setTool('orbit',$('tool-orbit'));
 curMode='rgb'; document.querySelectorAll('.mode-btn').forEach(b=>b.classList.toggle('active',b.dataset.mode==='rgb'));
 onPresetViewChange();
}
function showStats(sc,a,b){
 if(!a||!b) return;
 $('lblLeft').textContent=(sc.variants.length>1?'A　':'')+(names[a.variant_id]||a.label);
 $('lblRight').textContent=curMode==='error_heatmap'?'| A − B |　×'+$('errorGain').value:'B　'+(names[b.variant_id]||b.label);
 const formatSize=v=>(sc.undo&&v.variant_id==='orig'?'≈':'')+v.disk_mb.toFixed(v.disk_mb<1?3:2)+' MB';
 $('leftSize').textContent=formatSize(a);
 $('rightSize').textContent=formatSize(b);
 $('statRightSize').textContent=b.ratio.toFixed(1)+'×';
 const saved=100*(1-b.disk_mb/sc.orig_mb);
 $('savings').textContent=saved.toFixed(1)+'%';
 $('saveBar').style.width=Math.max(0,saved)+'%';
 $('legend').textContent=({prune_map:'绿 · 保留　红 · 剪除　金 · ROI　预置模型按重要性估算',ellipsoids:'按旋转分量着色'})[curMode]||'';
}
function toggleRoi(){
 highlight=!highlight; $('toggleRoi').textContent=highlight?'隐藏':'显示'; requestRender();
}
async function clearRoi(){
 await api('/api/edit/clear_roi',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scene_id:activeId})});
 $('editToast').textContent='';requestRender();
}
function budgetGuide(){
 const mb=+$('targetMbSlider').value;
 $('targetMbVal').textContent=mb.toFixed(2)+' MB';
 const sc=getCurScene();
 if(!sc)return;
 $('budgetGuide').innerHTML=`<div>${[.5,1,1.5,3].map(x=>'<button onclick="setBudget('+x+')">'+x+' MB</button>').join('')}</div>
  相当于原稿体积的 <b>${(100*mb/sc.orig_mb).toFixed(2)}%</b>。若按 500 KiB/s 传输，预算大小的主包约需 <b>${(mb*1024/500).toFixed(2)} 秒</b>。实际大小以编码结果为准。`;
}
function setBudget(value){$('targetMbSlider').value=value; budgetGuide();}
async function useTrialRegion(){
 const d=trialData;
 $('trial').close();
 restorePose(d.params);
 if(await runBoxAction('lock_roi',d.params.box_norm)){
   $('toast').hidden=true; switchTab('compress',document.querySelectorAll('.tab-btn')[2]);
 }
}
function startTrial(){
 if(curTool==='trial')return setTool('orbit',$('tool-orbit'));
 switchTab('viewer',document.querySelector('.tab-btn'));
 if(curMode!=='rgb')setRenderMode('rgb',document.querySelector('[data-mode=rgb]'));
 setTool('trial',$('selectTrial'));
}
function presetTrial(){
 const [,i,box]=presets[activeId];
 switchTab('viewer',document.querySelector('.tab-btn'));
 const p=trialData?.params;
 if(inClass() && trialData?.choices && p.fraction===.1 && p.view_idx===i &&
    !p.yaw_deg && !p.pitch_deg && p.zoom===1 && !p.pan_x && !p.pan_y &&
    box.every((v,j)=>v===p.box_norm[j]))return showTrial();
 $('viewIdxSlider').value=i; onPresetViewChange(); runTrial(box);
}
document.querySelectorAll('[data-f]').forEach(b=>b.onclick=()=>{
 document.querySelector('#fractions .chosen').classList.remove('chosen'); b.classList.add('chosen');
});
function pose(){
 return {scene_id:activeId,yaw_deg:yaw,pitch_deg:pitch,zoom,pan_x:panX,pan_y:panY,view_idx:viewIdx};
}
function restorePose(p){
 yaw=p.yaw_deg; pitch=p.pitch_deg; zoom=p.zoom; panX=p.pan_x;panY=p.pan_y;
 viewIdx=p.view_idx; $('viewIdxSlider').value=viewIdx;$('viewIdxLabel').textContent=viewIdx;
}
async function runTrial(box){
 setTool('orbit',$('tool-orbit'));
 stopSweep();
 const params={...pose(),box_norm:box,fraction:inClass() ? .1 : +document.querySelector('#fractions .chosen').dataset.f};
 if(inClass()||adaptive)return runAdaptive(params);
 const dialog=$('trial');
 dialog.classList.add('loading'); dialog.showModal();
 $('trialResult').innerHTML='<h2>正在编码两组模型…</h2><p>反投影选区 → 固定保留率 → 独立编码与解码 → 逐像素计算误差</p><progress></progress>';
 try{
   const d=await api('/api/roi_trial',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(params)}).then(r=>r.json());
   if(activeId!==params.scene_id){dialog.close();return;}
   trialData={...d,params}; $('lastTrial').hidden=false;
   const sc=getCurScene();
   for(const r of d.rows){
     const v={variant_id:r.variant_id,disk_mb:r.bytes/1048576,num_gaussians:r.kept,ratio:sc.orig_mb*1048576/r.bytes,encoded:true};
     sc.variants=sc.variants.filter(i=>i.variant_id!==v.variant_id).concat(v);
     for(const el of [$('leftVarSel'),$('rightVarSel')])if(![...el.options].some(o=>o.value===v.variant_id))el.add(new Option(names[v.variant_id],v.variant_id));
   }
   if(dialog.open)showTrial();else requestRender();
 } catch(e){dialog.close();toast(e.message);}
 finally{dialog.classList.remove('loading');}
}
function showTrial(){
 if(trialData.choices)return showAdaptive();
 const d=trialData,[a,b]=d.rows, delta=b.inside_db-a.inside_db;
 const sign=n=>(n>0?'+':'')+n.toFixed(2);
 const cell=(k,title,unit)=>'<tr><td>'+title+'</td>'+[a,b].map(r=>'<td>'+(r[k]===null?'—':r[k].toFixed(2)+unit)+'</td>').join('')+'<td>'+(a[k]===null?'—':sign(b[k]-a[k])+unit)+'</td></tr>';
 $('trialResult').innerHTML=`
   <h2>框内画质变化 <em>${sign(delta)} dB</em></h2>
   <p>${d.scene_id}　机位 ${d.params.view_idx}　两组各保留 ${a.kept.toLocaleString()} 个高斯（${Math.round(d.params.fraction*100)}%）</p>
   <div class="crops">${[d.ref_crop,a.crop,b.crop].map((img,i)=>'<figure><img src="data:image/png;base64,'+img+'"><figcaption>'+['未压缩参考','A　无选区','B　选区优先'][i]+'</figcaption></figure>').join('')}</div>
   <div class="row"><button id="simpleMap" class="plain">高斯资源重分配</button>
   <button id="heatSwitch" class="plain">查看误差热图 ×5</button></div>
   <div id="simpleAllocation" hidden></div>
   <table><thead><tr><th>指标</th><th>A</th><th>B</th><th>B − A</th></tr></thead><tbody>
   ${cell('inside_db','框内 PSNR',' dB')}${cell('outside_db','框外 PSNR',' dB')}${cell('full_db','整图 PSNR',' dB')}
   <tr><td>选中点保留</td><td>${a.selected_kept} / ${d.selected}</td><td>${b.selected_kept} / ${d.selected}</td><td>${b.selected_kept-a.selected_kept}</td></tr>
   <tr><td>文件体积</td><td>${(a.bytes/1024).toFixed(1)} KiB</td><td>${(b.bytes/1024).toFixed(1)} KiB</td><td>${sign(100*(b.bytes/a.bytes-1))}%</td></tr></tbody></table>
   <p>参考为同机位未压缩渲染，PSNR 越高越接近参考。仅 B 对本次选区优先剪枝和分配精度。两组点数相同，字节数可不同。实验独立于已锁定的 ROI。</p>`;
 $('simpleMap').hidden=!d.allocation;
 $('simpleMap').onclick=()=>{
   const panel=$('simpleAllocation');
   panel.hidden=!panel.hidden;
   $('heatSwitch').hidden=!panel.hidden;
   $('trialResult').querySelector('table').hidden=!panel.hidden;
   $('trialResult').querySelector('.crops').hidden=!panel.hidden;
   $('simpleMap').textContent=panel.hidden?'高斯资源重分配':'返回对照表';
   if(!panel.hidden)paintAllocation(panel,d.allocation,d.params.box_norm,a,b);
 };
 let heat=false;
 $('heatSwitch').onclick=()=>{
   heat=!heat;
   document.querySelectorAll('.crops img').forEach((el,i)=>{if(i)el.src='data:image/png;base64,'+d.rows[i-1][heat?'heat':'crop']});
   $('heatSwitch').textContent=heat?'恢复原色对比':'查看误差热图 ×5';
 };
 if(!$('trial').open)$('trial').showModal();
}
function downloadTrial(){
 const link=document.createElement('a');
 link.href=URL.createObjectURL(new Blob([JSON.stringify(trialData,null,2)],{type:'application/json'}));
 link.download='LiteGS-'+activeId+'-ROI-'+Date.now()+'.json';link.click();
 setTimeout(()=>URL.revokeObjectURL(link.href),5000);
}
function applyPair(){
 if(trialData.choices)return applyAdaptive();
 $('trial').close(); switchTab('viewer',document.querySelector('.tab-btn'));
 restorePose(trialData.params);
 $('leftVarSel').value='trial_a'; $('rightVarSel').value='trial_b';
 if(highlight)toggleRoi();
 const [x,,x2]=trialData.params.box_norm;curtainRatio=(x+x2)/2;
 setRenderMode('rgb',document.querySelector('[data-mode=rgb]'));
}
$('trial').addEventListener('cancel',e=>{if($('trial').classList.contains('loading'))e.preventDefault()});
window.addEventListener('pointercancel',()=>{dragState=null;boxStart=null;selRect.style.display='none'});
window.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||e.target.matches('input,select,textarea')||$('trial').open||$('formation').open)return;
 if(e.key==='Escape'){dragState=null;boxStart=null;selRect.style.display='none';stopSweep();setTool('orbit',$('tool-orbit'));if(document.body.classList.contains('focus'))focusView();}
 if(!$('pane-viewer').classList.contains('active'))return;
 if(e.key.toLowerCase()==='f')focusView();
 if(e.key==='0')resetOrbit();
 if(e.key.toLowerCase()==='s')sweep();
 if(['1','2','3','4'].includes(e.key)){
   const b=document.querySelectorAll('.mode-btn')[+e.key-1];
   if(b.offsetWidth)b.click();
 }
});
