// 18-byte splats from pack_model_for_webgl, sorted back-to-front on pose changes.
function makeViewer(canvas, status, unavailable) {
  const gl=canvas.getContext("webgl2",{alpha:false,antialias:false});
  const cpu=gl?null:canvas.getContext("2d",{alpha:false});
  if(!gl&&!cpu)throw Error("No renderer");
  let frame;
  // Canvas fallback projects the same 3D centers. It does not emulate Gaussian shading.
  function drawCloud(vm,w,h,f,n){
    if(!frame||frame.width!==w||frame.height!==h)frame=cpu.createImageData(w,h);
    const data=frame.data;
    data.fill(0);
    const size=points?1:3;
    for(let i=0;i<n*14;i+=14){
      const x=sorted[i],y=sorted[i+1],z=sorted[i+2];
      const k=f/(vm[2]*x+vm[6]*y+vm[10]*z+vm[14]);
      const u=Math.floor(w/2+k*(vm[0]*x+vm[4]*y+vm[8]*z+vm[12]));
      const v=Math.floor(h/2+k*(vm[1]*x+vm[5]*y+vm[9]*z+vm[13]));
      if(u<0||v<0||u+size>w||v+size>h)continue;
      for(let dy=0;dy<size;dy++)for(let dx=0;dx<size;dx++){
        const j=4*((v+dy)*w+u+dx);
        data[j]=255*sorted[i+10];data[j+1]=255*sorted[i+11];data[j+2]=255*sorted[i+12];data[j+3]=255;
      }
    }
    cpu.putImageData(frame,0,0);
  }
  function program(vs,fs) {
    const p=gl.createProgram();
    for(const [type,text] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
      const shader=gl.createShader(type);
      gl.shaderSource(shader,text);
      gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(p,shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(p);
    if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));
    return {id:p,view:gl.getUniformLocation(p,"u_view"),camera:gl.getUniformLocation(p,"u_cam")};
  }
  let splats,dots;
  if(gl){
    splats=program(vsSrc,fsSrc);
    dots=program(`#version 300 es
      layout(location=1) in vec3 xyz; layout(location=4) in vec4 rgba;
      uniform mat4 u_view; uniform vec4 u_cam; out vec3 rgb;
      void main(){
        vec4 p=u_view*vec4(xyz,1.);
        gl_Position=vec4(2.*u_cam.x*p.x/u_cam.z,-2.*u_cam.y*p.y/u_cam.w,0.,p.z);
        gl_PointSize=2.2;rgb=rgba.rgb;
      }`,`#version 300 es
      precision mediump float; in vec3 rgb;out vec4 result;
      void main(){result=vec4(rgb,1.);}`);
    const quad=gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER,quad);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
    const buffer=gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    for(const [loc,size,offset] of [[1,3,0],[2,3,12],[3,4,24],[4,4,40]]){
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc,size,gl.FLOAT,false,56,offset);
      gl.vertexAttribDivisor(loc,1);
    }
    gl.clearColor(.055,.055,.055,1);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  }
  let meta, packed, sorted, buckets, available=0, percent=100, points=false;
  let yaw=0,pitch=0,zoom=1,request,queued=false;
  const counts=new Uint32Array(8192);
  function repaint(){
    if(queued)return;
    queued=true;
    requestAnimationFrame(draw);
  }
  function draw(){
    queued=false;
    if(!available||!canvas.clientWidth||gl?.isContextLost())return;
    const dpr=Math.min(devicePixelRatio||1,1.65,(cpu?480:900)/Math.max(canvas.clientWidth,canvas.clientHeight));
    const w=Math.round(canvas.clientWidth*dpr),h=Math.round(canvas.clientHeight*dpr);
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;gl?.viewport(0,0,w,h)}
    const r=meta.pivot||cameraRadius(meta.init_viewmat,meta.center);
    const vm=orbitCamera(meta.init_viewmat,yaw,pitch,r,r);
    const n=Math.min(available,Math.round(meta.n*percent/100));
    counts.fill(0);
    // Reciprocal depth keeps distant outliers from consuming most sorting bins.
    let visible=0;
    for(let i=0;i<n;i++){
      const j=14*i,z=vm[2]*packed[j]+vm[6]*packed[j+1]+vm[10]*packed[j+2]+vm[14];
      if(z<=.1||masks[index]?.[i]){buckets[i]=-1;continue}
      const bin=Math.floor(8191*r/(r+z));
      buckets[i]=bin;counts[bin]++;visible++;
    }
    for(let b=1;b<counts.length;b++)counts[b]+=counts[b-1];
    for(let i=n-1;i>=0;i--){
      const b=buckets[i];
      if(b<0)continue;
      const to=14*(--counts[b]);
      for(let k=0;k<14;k++)sorted[to+k]=packed[i*14+k];
    }
    const fit=Math.max(w,h);
    const f=meta.focal_ratio*fit*zoom;
    if(cpu){
      drawCloud(vm,w,h,f,visible);
      report(visible);
      return;
    }
    gl.bufferSubData(gl.ARRAY_BUFFER,0,sorted,0,visible*14);
    const p=points?dots:splats;
    gl.useProgram(p.id);
    gl.uniformMatrix4fv(p.view,false,vm);
    gl.uniform4f(p.camera,f,f,w,h);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArraysInstanced(points?gl.POINTS:gl.TRIANGLE_STRIP,0,points?1:4,visible);
    report(visible);
  }
  function unpack(raw,offset){
    const dv=new DataView(raw);
    for(let i=0;i<raw.byteLength/18;i++){
      const j=14*(i+offset),u=18*i;
      for(let k=0;k<3;k++){
        packed[j+k]=dv.getUint16(u+k*2,true)*meta.xyz_span[k]/65535+meta.xyz_min[k];
        packed[j+k+3]=Math.exp(dv.getUint8(u+6+k)*meta.sc_span[k]/255+meta.sc_min[k]);
      }
      let norm=0;
      for(let k=0;k<4;k++){
        const q=dv.getInt8(u+9+k);
        norm+=q*q;packed[j+6+k]=q;
        packed[j+10+k]=dv.getUint8(u+13+k)/255;
      }
      norm=Math.sqrt(norm)||1;
      for(let k=0;k<4;k++)packed[j+6+k]/=norm;
    }
    available=offset+raw.byteLength/18;
    repaint();
  }
  let anim=0;
  function stop(){cancelAnimationFrame(anim);anim=0}
  function reset(){stop();yaw=pitch=0;zoom=1;repaint()}
  async function load(sid){
    request?.abort();
    request=new AbortController();
    const {signal}=request;
    masks=[null];index=0;pins=[];poses=[];touches.clear();
    meta=sceneData[sid];available=0;
    packed=new Float32Array(meta.n*14);
    sorted=new Float32Array(packed.length);
    buckets=new Int16Array(meta.n);
    gl?.bufferData(gl.ARRAY_BUFFER,packed.byteLength,gl.DYNAMIC_DRAW);
    reset();
    for(const [part,start,end] of [["base",0,meta.first],["detail",meta.first,meta.n]]){
      const response=await fetch("media/"+sid+"."+part+".bin",{signal});
      const raw=await response.arrayBuffer();
      if(signal.aborted)return;
      if(!response.ok||raw.byteLength!==(end-start)*18)throw Error("Missing preview");
      unpack(raw,start);
    }
  }
  let masks=[null], index=0, pins=[],poses=[];
  function projection(){
    const r=cameraRadius(meta.init_viewmat,meta.center),v=orbitCamera(meta.init_viewmat,yaw,pitch,r,r);
    const f=meta.focal_ratio*Math.max(canvas.width,canvas.height)*zoom;
    return i=>{
      const j=i*14,x=packed[j],y=packed[j+1],z=packed[j+2],depth=v[2]*x+v[6]*y+v[10]*z+v[14];
      return [.5+f*(v[0]*x+v[4]*y+v[8]*z+v[12])/depth/canvas.width,.5+f*(v[1]*x+v[5]*y+v[9]*z+v[13])/depth/canvas.height,depth]
    };
  }
  function report(n){
    const project=projection();
    status(n,available===meta.n,{yaw,pitch,zoom,index,redo:index<masks.length-1,poses:poses.length,
      pins:pins.map(i=>masks[index]?.[i]||i>=meta.n*percent/100?null:project(i)),playing:!!anim});
  }
  function edit(op,box){
    stop();
    if(!available||available<meta.n)return '模型载入后即可编辑';
    if(op==='pin'){
      const project=projection();
      let best=.035**2,at=-1;
      for(let i=0;i<available*percent/100;i++){
        if(masks[index]?.[i]||packed[i*14+13]<.18)continue;
        const [x,y,z]=project(i),d=(x-box[0])**2+(y-box[1])**2;
        if(z>.1&&d<best){best=d;at=i}
      }
      if(at<0)return '这里没有可见点，试试主体内部';
      if(pins.length>=8)pins.shift();
      pins.push(at)
    }else if(op==='crop'||op==='erase'){
      const project=projection(),mask=new Uint8Array(available);
      let left=0;
      for(let i=0;i<available;i++){
        const [x,y,z]=project(i);
        const inside=z>.1&&x>=box[0]&&x<=box[2]&&y>=box[1]&&y<=box[3];
        mask[i]=masks[index]?.[i]||Number(inside===(op==='erase'));
        left+=1-mask[i]
      }
      if(!left)return '选区没有留下可显示的点';
      masks.splice(index+1);masks.push(mask);index++;
      if(index>20){masks.splice(1,1);index--}
    }else if(op==='undo')index=Math.max(0,index-1);
    else if(op==='redo')index=Math.min(masks.length-1,index+1);
    else if(op==='restore'){masks=[null];index=0}
    else if(op==='clean'){pins=[];poses=[]}
    else if(op==='save'){if(poses.length===8)poses.shift();poses.push([yaw,pitch,zoom])}
    else if(op==='play'){
      const keys=poses.length>1?poses:[[0,0,1],[-.18,.04,1.13],[.18,-.03,1.18],[0,0,1]];
      const start=performance.now();
      function move(t){
        let f=Math.min(keys.length-1,Math.max(0,(t-start)/1800)),a=Math.min(keys.length-2,Math.floor(f));
        const k=(1-Math.cos(Math.PI*(f-a)))/2;
        [yaw,pitch,zoom]=keys[a].map((v,j)=>v+(keys[a+1][j]-v)*k);
        anim=f<keys.length-1?requestAnimationFrame(move):0;repaint()
      }
      anim=requestAnimationFrame(move)
    }
    repaint();
  }
  const touches=new Map();
  const span=()=>{const [a,b]=touches.values();return Math.hypot(a.x-b.x,a.y-b.y)||1};
  function magnify(k){zoom=Math.max(.72,Math.min(3.5,zoom*k));repaint()}
  canvas.onpointerdown=e=>{
    stop();repaint();canvas.setPointerCapture(e.pointerId);
    touches.set(e.pointerId,{x:e.clientX,y:e.clientY});
  };
  canvas.onpointermove=e=>{
    const old=touches.get(e.pointerId);
    if(!old)return;
    const before=touches.size===2?span():0;
    touches.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(before){magnify(span()/before);return}
    const ax=.42,ay=.30,speed=.003;
    yaw=Math.max(-ax,Math.min(ax,yaw-(e.clientX-old.x)*speed/zoom));
    pitch=Math.max(-ay,Math.min(ay,pitch+(e.clientY-old.y)*speed/zoom));
    repaint();
  };
  canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=e=>touches.delete(e.pointerId);
  canvas.addEventListener("wheel",e=>{e.preventDefault();stop();magnify(Math.exp(-e.deltaY*.001))},{passive:false});
  canvas.addEventListener("webglcontextlost",()=>{request?.abort();unavailable()});
  window.addEventListener("resize",repaint);
  return {software:!!cpu,load,edit,stop,reset,repaint,magnify,density:value=>{percent=value;repaint()},dots:value=>{points=value;repaint()}};
}
