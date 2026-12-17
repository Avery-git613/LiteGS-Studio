// Show the real point sets behind an A/B comparison. The map uses the trial camera.
function paintAllocation(panel, change, box, before, after) {
 const [x,y,u,v]=box, fmt=n=>n.toLocaleString();
 const signed=n=>(n>0?'+':'')+fmt(n);
 const rect=`left:${x*100}%;top:${y*100}%;width:${(u-x)*100}%;height:${(v-y)*100}%`;
 const gain=change.added_roi-change.removed_roi;
 panel.innerHTML= `
 <div class="changeGrid">
  <div class="changeCanvas">
   <div class="changePhoto">
    <img src="data:image/jpeg;base64,${change.image}" alt="底稿中补回和让出的高斯点投影">
    <img class="changeDetail" src="data:image/png;base64,${trialData.ref_crop}" style="${rect}" alt="">
    <i style="${rect}"></i>
   </div>
  </div>
  <section class="changeInfo">
   <h3>高斯资源重分配</h3>
   <div class="changeCounts">
    <span>● 补回<b>${signed(change.added)}</b></span>
    <span>● 让出<b>${signed(-change.removed)}</b></span>
   </div>
   <div class="miniPair">${[before,after].map((r,i)=>'<figure><img src="data:image/png;base64,'+r.crop+'" alt=""><figcaption>'+(i?'保护后':'基准')+'</figcaption></figure>').join('')}</div>
   <div class="balance"><span>选区净变化 <b>${signed(gain)}</b></span><span>其余净变化 <b>${signed(change.added-change.removed-gain)}</b></span></div>
   <p>选区保留 ${fmt(before.selected_kept)} → ${fmt(after.selected_kept)} 点<br>文件大小 ${fmt(before.bytes)} → ${fmt(after.bytes)} 字节</p>
   <p>${change.added||change.removed?'按三维点编号统计，颜色标出当前视角可见的变化。':'当前保留基准方案，没有点被调换。'}</p>
  </section>
 </div>`;
}

$('tolerance').oninput=()=>{
 $('tolValue').value=Number($('tolerance').value).toFixed(2)+' dB';
};

// Serialize slider updates. The chosen codec stream on the server must match
// the numbers in the dialog, even when the pointer crosses several thresholds.
function bindTolerance(d, refresh) {
 const slider=$('liveTolerance'), dialog=$('trial');
 let pending=null, busy=false;
 const setBusy=on=>{
   busy=on;
   for(const el of dialog.querySelectorAll('.actions button, .online'))el.disabled=on;
   dialog.classList.toggle('selecting',on);
 };
 slider.oninput=async()=>{
   pending=Number(slider.value);
   $('liveTolValue').value=pending.toFixed(2)+' dB';
   if(busy)return;
   setBusy(true);
   try {
    while(pending!==null && trialData===d){
     const tolerance=pending;
     pending=null;
     const update=await api('/api/refine/select',{method:'POST',headers:{'Content-Type':'application/json'},
       body:JSON.stringify({scene_id:d.params.scene_id,trial_id:d.trial_id,tolerance})}).then(r=>r.json());
     if(trialData!==d)return;
     d.params.tolerance=tolerance;
     d.selected=update.selected;
     for(const row of d.choices)row.eligible=update.eligible.includes(row.key);
     $('tolerance').value=tolerance;
     $('tolerance').oninput();
     const row=d.choices.find(r=>r.key===d.selected);
     const sc=getCurScene();
     Object.assign(sc.variants.find(v=>v.variant_id==='rate_c'),{
       disk_mb:row.bytes/1048576,ratio:sc.orig_mb*1048576/row.bytes,num_gaussians:row.kept});
     if(pending===null)refresh();
    }
   }catch(err){
    pending=null;
    dialog.close();
    trialData=null;
    $('lastTrial').hidden=true;
    toast(err.message);
    await refreshScenesKeepActive();
   }finally{
    setBusy(false);
    if(!dialog.open)requestRender();
   }
 };
}

const movie=$('formation'), seek=$('buildSeek');
let movieFrames=[], animation=0, generation=0;
function pauseBuild(){
 cancelAnimationFrame(animation);
 animation=0;
 $('buildPlay').textContent=+seek.value===+seek.max?'重播':'继续';
}
function showBuildFrame(i){
 const frame=movieFrames[i];
 seek.value=i;
 $('buildImage').src=frame.src;
 const u=i/(movieFrames.length-1);
 $('buildStage').textContent=u===1?'完整场景':u<.33?'稀疏点迹':u<.72?'轮廓浮现':'细节填充';
 $('buildCount').textContent=frame.count.toLocaleString()+' 个高斯点';
 $('buildPct').value=(100*frame.count/movieFrames.at(-1).count).toFixed(1)+'%';
}
function playBuild(){
 if(+seek.value===+seek.max)showBuildFrame(0);
 $('buildPlay').textContent='暂停';
 const first=+seek.value;
 let start;
 function tick(t){
   // First RAF may carry an earlier timestamp than the initiating event.
   start??=t;
   const i=Math.min(movieFrames.length-1,first+Math.floor((t-start)/110));
   if(i!==+seek.value)showBuildFrame(i);
   if(i===movieFrames.length-1)pauseBuild();
   else animation=requestAnimationFrame(tick);
 }
 animation=requestAnimationFrame(tick);
}
$('buildPlay').onclick=()=>animation?pauseBuild():playBuild();
seek.oninput=()=>{pauseBuild();showBuildFrame(+seek.value)};
movie.onclose=()=>{
 generation++;
 pauseBuild();
 movieFrames=[];
 $('buildImage').removeAttribute('src');
};
$('buildScene').onclick=async()=>{
 const current=++generation;
 stopSweep();
 $('buildControls').hidden=$('buildImage').hidden=$('buildHud').hidden=true;
 $('buildWait').hidden=false;
 movie.showModal();
 try{
   const data=await api('/api/formation',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify(pose())}).then(r=>r.json());
   if(current!==generation||!movie.open)return;
   movieFrames=data.frames.map(f=>({count:f.count,src:'data:image/jpeg;base64,'+f.image}));
   seek.max=movieFrames.length-1;
   showBuildFrame(0);
   $('buildControls').hidden=$('buildImage').hidden=$('buildHud').hidden=false;
   $('buildWait').hidden=true;
   playBuild();
 }catch(err){
   if(current===generation){movie.close();toast(err.message)}
 }
};
