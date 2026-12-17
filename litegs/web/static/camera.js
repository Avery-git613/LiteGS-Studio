// COLMAP stores the world-to-camera matrix row-major. Orbit around a point
// on its optical axis so a zero rotation preserves the calibrated roll, too.
function orbitCamera(m, yaw, pitch, radius, distance, panX=0, panY=0) {
  const c=Math.cos(yaw), s=Math.sin(yaw), a=Math.cos(pitch), b=Math.sin(pitch);
  const vm=new Float32Array(16);
  for(let col=0; col<4; col++){
    const x=m[col], y=m[4+col], z=m[8+col]-(col===3?radius:0);
    const u=c*x-s*z, v=s*x+c*z;
    vm[4*col]=u;
    vm[4*col+1]=a*y+b*v;
    vm[4*col+2]=a*v-b*y;
  }
  vm[12]+=panX; vm[13]+=panY; vm[14]+=distance; vm[15]=1;
  return vm;
}
function cameraRadius(m, center){
  return Math.max(.5, m[8]*center[0]+m[9]*center[1]+m[10]*center[2]+m[11]);
}
