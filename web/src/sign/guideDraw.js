// Skeleton pictures of the sign guide, shared by two pages:
//   * the illustrated guide (scripts/sign/basic/guide_template.html → web/public/huong-dan-ki-hieu.html);
//     make_guide.py pastes this file into the page at /*__GUIDE_DRAW__*/ and drops the `export `
//     keywords, so the guide stays one self-contained HTML file with no build step;
//   * the "Tập kí" practice panel of the Kí hiệu screen (web/src/screens/SignPractice.tsx).
// Plain JavaScript for that reason; the types are in guideDraw.d.ts.
//
// A guide clip (scripts/sign/basic/guide_clips.py) is base64 int8, 110 bytes per frame:
// 13 pose points x,y (/40), then the right and the left hand, each a wrist x,y (/40) and
// 20 points relative to it (/120). -128 marks a missing point or hand.

export const HAND_BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

/** Frames of a guide form plus the frames worth showing on their own, decoded once and kept on
 *  the form (`_d`): hold (the slowest frame mid-clip), k0 / k1 (start / end pictures), the signing
 *  hand's path (trail) and how far it gets from where it started (tlen), the hand's size (ext). */
export function decodeForm(f){
  if(f._d)return f._d;
  const b=atob(f.data),a=new Int8Array(b.length);for(let i=0;i<b.length;i++)a[i]=(b.charCodeAt(i)<<24)>>24;
  const P=110,n=Math.floor(a.length/P),fr=[];
  for(let k=0;k<n;k++){
    const o=k*P,pose=[];
    for(let i=0;i<13;i++){const x=a[o+2*i],y=a[o+2*i+1];pose.push(x===-128?null:[x/40,y/40])}
    const hands=[];
    for(let s=0;s<2;s++){
      const h=o+26+42*s;
      if(a[h]===-128){hands.push(null);continue}
      const wx=a[h]/40,wy=a[h+1]/40,pts=[[wx,wy]];
      for(let i=0;i<20;i++)pts.push([wx+a[h+2+2*i]/120,wy+a[h+3+2*i]/120]);
      // a hand far from its arm's wrist is a detection error in the source data: hide it
      const pw=pose[s===0?10:9];
      hands.push(pw&&Math.hypot(pw[0]-wx,pw[1]-wy)>0.75?null:pts);
    }
    fr.push({pose,hands});
  }
  // hold frame: the slowest frame of the signing hand in the middle of the clip
  let best=Math.floor(n/2),bv=1e9;
  for(let k=Math.floor(n*.2);k<Math.ceil(n*.85);k++){
    const a1=fr[k].hands[0],a0=fr[k-1]&&fr[k-1].hands[0];if(!a1||!a0)continue;
    const v=Math.hypot(a1[0][0]-a0[0][0],a1[0][1]-a0[0][1]);if(v<bv){bv=v;best=k}
  }
  // inset scale: the signing hand's size over the clip
  // (a typical frame's spread, not the largest: one bad detection must not shrink every frame)
  const exts=[];for(const q of fr){const h=q.hands[0];if(!h)continue;let mx=0,my=0;for(const p of h){mx+=p[0];my+=p[1]}mx/=21;my/=21;
    let e=0;for(const p of h)e=Math.max(e,Math.hypot(p[0]-mx,p[1]-my));exts.push(e)}
  exts.sort((x,y)=>x-y);const ext=Math.max(0.08,exts.length?exts[Math.floor(exts.length*0.6)]:0.2);
  // start / end of the sign: the stillest frame of the signing hand in the first and in the last third
  // of the span it is up (same rule as guide_clips.py keyframes(), which stores it as desc.kf)
  const wr=fr.map(q=>q.hands[0]?q.hands[0][0]:null);
  let act=[];for(let k=0;k<n;k++)if(wr[k]&&wr[k][1]<1.1)act.push(k);
  if(act.length<2){act=[];for(let k=0;k<n;k++)if(wr[k])act.push(k)}
  let k0=best,k1=best;
  if(f.desc&&Array.isArray(f.desc.kf)&&f.desc.kf.length===2){[k0,k1]=f.desc.kf}
  else if(act.length){
    const a0=act[0],b0=act[act.length-1];
    const sp=k=>{if(!wr[k])return 1e9;const ds=[k-1,k+1].filter(j=>j>=0&&j<n&&wr[j]).map(j=>Math.hypot(wr[j][0]-wr[k][0],wr[j][1]-wr[k][1]));return ds.length?ds.reduce((x,y)=>x+y)/ds.length:1e9};
    const third=Math.max(1,Math.round((b0-a0+1)*0.35));
    let v0=1e18,v1=1e18;
    for(let k=a0;k<a0+third;k++){const v=sp(k);if(v<v0){v0=v;k0=k}}
    for(let k=b0-third+1;k<=b0;k++){const v=sp(k);if(v<v1){v1=v;k1=k}}
    if(k1<=k0)k1=b0;
  }
  k0=Math.max(0,Math.min(n-1,k0));k1=Math.max(0,Math.min(n-1,k1));
  // the signing hand's path over the span it is up (drawn as a dotted trail with an arrow)
  const ta=act.length?Math.min(k0,act[0]):k0,tb=act.length?Math.max(k1,act[act.length-1]):k1;
  const trail=[];for(let k=ta;k<=tb;k++)if(wr[k])trail.push(wr[k]);
  // how far the hand gets from where it started (a still hand's tremor must not draw an arrow)
  let tlen=0;for(const p of trail)tlen=Math.max(tlen,Math.hypot(p[0]-trail[0][0],p[1]-trail[0][1]));
  f._d={fr,hold:best,ext,k0,k1,trail,tlen};return f._d;
}

/** Draws frame k of a form on a canvas, sized to the canvas's box × devicePixelRatio:
 *  body and head in bone colour, the signing hand (dom) and the other hand (non), an enlarged
 *  signing hand in a circle at the top right. opts.trail adds the hand's dotted path with an
 *  arrow, opts.mirror flips left and right (to copy it like a mirror), opts.col holds the colours
 *  {bone, dom, non, paper2, line} as canvas colour strings. */
export function drawForm(cv,form,k,opts){
  const trail=!!opts.trail,mirror=!!opts.mirror,COL=opts.col;
  const d=decodeForm(form),fr=d.fr[Math.max(0,Math.min(d.fr.length-1,k))];
  const r=cv.getBoundingClientRect(),dpr=Math.min(2,devicePixelRatio||1);
  const W=Math.max(1,Math.round(r.width*dpr)),H=Math.max(1,Math.round(r.height*dpr));
  if(cv.width!==W||cv.height!==H){cv.width=W;cv.height=H}
  const c=cv.getContext('2d');if(!c||!fr)return;c.clearRect(0,0,W,H);
  const s=Math.min(W/3.1,H/2.9),cx=W*0.42,cy=H*0.47,lw=Math.max(1.5,s*0.035);
  const X=p=>cx+(mirror?-p[0]:p[0])*s, Y=p=>cy+p[1]*s;
  const P=fr.pose;c.lineCap='round';c.lineJoin='round';
  const seg=(a,b,col,w)=>{if(!a||!b)return;c.strokeStyle=col;c.lineWidth=w;c.beginPath();c.moveTo(X(a),Y(a));c.lineTo(X(b),Y(b));c.stroke()};
  // body: shoulders, torso, arms ending at the hand's wrist when seen; head from the eyes and nose
  const wr=[fr.hands[1]?fr.hands[1][0]:P[9],fr.hands[0]?fr.hands[0][0]:P[10]];
  seg(P[5],P[6],COL.bone,lw*2.2);seg(P[5],P[11],COL.bone,lw*1.6);seg(P[6],P[12],COL.bone,lw*1.6);seg(P[11],P[12],COL.bone,lw*1.6);
  seg(P[5],P[7],COL.bone,lw*2);seg(P[7],wr[0],COL.bone,lw*1.8);seg(P[6],P[8],COL.bone,lw*2);seg(P[8],wr[1],COL.bone,lw*1.8);
  if(P[0]&&P[5]&&P[6]){
    const ey=P[1]&&P[2]?(P[1][1]+P[2][1])/2:P[0][1]-.1,hx=P[0][0],hy=(ey+P[0][1])/2+.02,R=.33;
    c.strokeStyle=COL.bone;c.lineWidth=lw*1.6;c.beginPath();c.ellipse(X([hx,0]),Y([0,hy]),R*s*.86,R*s*1.08,0,0,7);c.stroke();
    seg([(P[5][0]+P[6][0])/2,(P[5][1]+P[6][1])/2],[hx,hy+R*1.05],COL.bone,lw*1.6);
    c.fillStyle=COL.bone;for(const e of [P[1],P[2]])if(e){c.beginPath();c.arc(X(e),Y(e),lw*1.3,0,7);c.fill()}
    if(P[3]&&P[4])seg(P[3],P[4],COL.bone,lw*1.4);
  }
  const hand=(h,col,w,map)=>{if(!h)return;c.strokeStyle=col;c.lineWidth=w;for(const [a,b] of HAND_BONES){c.beginPath();c.moveTo(...map(h[a]));c.lineTo(...map(h[b]));c.stroke()}
    c.fillStyle=col;for(const i of [4,8,12,16,20]){c.beginPath();c.arc(...map(h[i]),w*.95,0,7);c.fill()}};
  if(trail&&d.trail.length>2&&d.tlen>0.25){
    const T=d.trail,p0=T[0],pn=T[T.length-1],pm=T[Math.max(0,T.length-3)];
    c.save();c.globalAlpha=.5;c.strokeStyle=COL.dom;c.fillStyle=COL.dom;c.lineWidth=lw*1.2;c.setLineDash([lw*1.5,lw*1.7]);
    c.beginPath();T.forEach((p,i)=>i?c.lineTo(X(p),Y(p)):c.moveTo(X(p),Y(p)));c.stroke();c.setLineDash([]);
    c.globalAlpha=.75;c.beginPath();c.arc(X(p0),Y(p0),lw*1.9,0,7);c.fill();
    const a=Math.atan2(Y(pn)-Y(pm),X(pn)-X(pm)),L=lw*5.5;
    c.beginPath();c.moveTo(X(pn),Y(pn));c.lineTo(X(pn)-L*Math.cos(a-.5),Y(pn)-L*Math.sin(a-.5));c.lineTo(X(pn)-L*Math.cos(a+.5),Y(pn)-L*Math.sin(a+.5));c.closePath();c.fill();
    c.restore();
  }
  hand(fr.hands[1],COL.non,lw*1.5,p=>[X(p),Y(p)]);
  hand(fr.hands[0],COL.dom,lw*1.7,p=>[X(p),Y(p)]);
  // inset: the signing hand, enlarged
  const h=fr.hands[0];
  const R=Math.min(W,H)*0.2,ix=W-R-8*dpr,iy=R+8*dpr;
  c.fillStyle=COL.paper2;c.strokeStyle=COL.line;c.lineWidth=dpr;c.beginPath();c.arc(ix,iy,R,0,7);c.fill();c.stroke();
  if(h){
    let mx=0,my=0;for(const p of h){mx+=p[0];my+=p[1]}mx/=21;my/=21;
    const k2=R*.8/d.ext;
    c.save();c.beginPath();c.arc(ix,iy,R-dpr,0,7);c.clip();
    hand(h,COL.dom,Math.max(1.5,R*.045),p=>[ix+(mirror?-(p[0]-mx):(p[0]-mx))*k2,iy+(p[1]-my)*k2]);
    c.restore();
  }
}

/** Frame of a form to show t ms into its loop: the clip at its own speed (twice as long when
 *  slow), then a 0.7 s pause on the last frame. */
export function frameAt(form,t,slow){
  const d=decodeForm(form),n=d.fr.length,dur=Math.max(400,form.ms)*(slow?2:1),per=dur/Math.max(1,n-1),pause=700;
  const cyc=dur+pause,u=((t%cyc)+cyc)%cyc;return u>=dur?n-1:Math.floor(u/per);
}

/** The numbered steps of a sign (a hand-written note, the measured steps, or the measured
 *  description) and, for a sign of a simple set learned with an added motion, how to make that
 *  motion (shown as one more step). */
export function signSteps(sg,fm){
  let st=sg.note?[sg.note]:(fm&&fm.desc&&fm.desc.steps)?fm.desc.steps:[fm&&fm.desc?fm.desc.text:''];
  if(sg.mark&&sg.mark.id==='lac')st=st.filter(x=>x!=='Giữ yên một nhịp.');  // the added shake replaces the hold
  return {steps:st.filter(Boolean),mark:sg.mark?sg.mark.how:null};
}
