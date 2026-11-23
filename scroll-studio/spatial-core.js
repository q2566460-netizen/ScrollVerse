(function(root){
'use strict';
function layout(W,H,T,protectedSpans=[],cost=[]){
 if(![W,H,T].every(Number.isFinite)||W<200||H<100||T<4||T>180)throw Error('长卷尺寸或总时长无效（4–180 秒）');
 let V=H*16/9;if(W<=V)throw Error('请使用宽于 16:9 的长卷');
 const guard=Math.round(H*.2),context=Math.round(H*.14),min=H*.65,max=H*1.48;
 const spans=protectedSpans.map(s=>[Math.max(0,s[0]-guard),Math.min(W,s[1]+guard)]);
 let cuts=[0],nominal=H*1.12;
 while(W-cuts.at(-1)>max){let prev=cuts.at(-1),aim=prev+nominal,lo=Math.ceil(prev+min),hi=Math.floor(Math.min(prev+max,W-min));let best=-1,bestCost=Infinity;
 for(let x=lo;x<=hi;x+=2){if(spans.some(s=>x>=s[0]&&x<=s[1]))continue;let c=(cost[x]||0)+Math.abs(x-aim)/H*8;if(c<bestCost){best=x;bestCost=c}}
 if(best<0)throw Error('保护区域过宽，无法安全切片。请缩小保护范围或改用更宽画幅模型。');cuts.push(best);if(cuts.length>24)throw Error('切片超过24张，请缩短长卷');}
 cuts.push(W);
 let slices=cuts.slice(0,-1).map((x,i)=>{let end=cuts[i+1],x0=Math.max(0,x-context),x1=Math.min(W,end+context),enter=x0/W*T,leave=x1>=W-V?T:Math.min(T,(x1+V*.88)/W*T),need=leave-enter+.35;
 return {index:i,coreStart:x,coreEnd:end,x0,x1,enter,leave,requiredSeconds:Math.max(4,Math.ceil(need)),exposureSeconds:need};});
 return {version:2,width:W,height:H,totalSeconds:T,viewport:V,cuts,slices,protectedSpans};
}
function camera(plan,t){let reveal=plan.width*Math.max(0,Math.min(1,t/plan.totalSeconds));return {reveal,x:Math.max(0,Math.min(plan.width-plan.viewport,reveal-plan.viewport*.88))};}
function checkDurations(plan,durations){plan.slices.forEach((s,i)=>{if(!Number.isFinite(durations[i])||durations[i]<s.exposureSeconds)throw Error('第 '+(i+1)+' 段实际时长不足，需要至少 '+s.exposureSeconds.toFixed(2)+' 秒；请缩短总展开时长后重新规划和生成。')});}
const api={layout,camera,checkDurations};if(typeof module!=='undefined')module.exports=api;else root.SpatialCore=api;
})(globalThis);

