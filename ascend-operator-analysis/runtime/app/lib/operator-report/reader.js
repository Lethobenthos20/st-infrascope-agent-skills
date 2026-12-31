(() => {
  "use strict";
  const get = id => document.getElementById(id);
  const {run,data,ontology,projections,physical,labels,annotations,groups,evidence,sourceSha256,ontologySha256,ruleSha256,inputSha256} =
    JSON.parse(get("data").textContent);
  const byId=new Map(data.rows.map(row=>[row.id,row]));
  const byPhase=new Map(data.phases.map(phase=>[phase,{rows:[],semantic:new Map(projections[phase].assignments.map(row=>[row.rowId,row]))}]));
  for(const row of data.rows)byPhase.get(row.phase).rows.push(row);
  const query=new URLSearchParams(location.search);
  const fragment=location.hash.includes("=")?new URLSearchParams(location.hash.slice(1)):new URLSearchParams();
  const option=key=>fragment.get(key)??query.get(key);
  const focus=option("row")??option("focus");
  const num=new Intl.NumberFormat("zh-CN",{maximumFractionDigits:3});
  const num2=new Intl.NumberFormat("zh-CN",{maximumFractionDigits:2});
  const pageSize=80;
  const colors={neutral:"#43596b",blue:"#185783",green:"#176348",cyan:"#195f6f",
    violet:"#77428d",amber:"#815310",rose:"#963c54"};
  const fills={neutral:"#eff3f6",blue:"#dbeefa",green:"#d8f1e6",cyan:"#dcf0f4",
    violet:"#eedff5",amber:"#fae8c7",rose:"#f8dfe6"};
  const fmt=value=>Number.isFinite(value)?num.format(value):"缺测";
  const pct=value=>Number.isFinite(value)?num2.format(value)+"%":"—";
  const name=row=>row.name||row.operator||row.type||row.id;
  const svgNS="http://www.w3.org/2000/svg";
  let selected=null, page=0, families=[], scoped=[], filtered=[], timelineRows=[], timeBound, timelineIndex, windows=[], activeWindowId="cycle";
  let phase=data.phases.includes(option("phase"))?option("phase"):byId.get(focus)?.phase??data.phases[0];
  let mode=option("aggregationMode")==="canonical"?"canonical":"layer";
  let unit=option("unit")==="us"?"us":"ms";
  const hasMainIn=p=>byPhase.get(p)?.rows.some(r=>byPhase.get(p).semantic.get(r.id)?.executionScope==="main");
  const requestedScope=option("executionScope");
  let scope=["all","main","mtp","periphery"].includes(requestedScope)?requestedScope:(hasMainIn(phase)?"main":"all");

  const elapsed=value=>{
    if(!Number.isFinite(value))return "缺测";
    return unit==="ms"?num.format(value/1000)+" ms":num.format(value)+" μs";
  };
  const elapsedUs=value=>Number.isFinite(value)?num.format(value)+" μs":"缺测";

  function element(tag,text,className){
    const node=document.createElement(tag);
    if(text!=null)node.textContent=String(text);
    if(className)node.className=className;
    return node;
  }
  function svgNode(tag,attributes,text){
    const node=document.createElementNS(svgNS,tag);
    for(const [key,value] of Object.entries(attributes))node.setAttribute(key,String(value));
    if(text!=null)node.textContent=text;
    return node;
  }
  function button(text,activate,className){
    const node=element("button",text,className);
    node.type="button";
    node.onclick=activate;
    return node;
  }
  function settings(id,options,retain=true){
    const target=get(id), previous=retain?target.value:"";
    target.replaceChildren(...options.map(([value,label])=>{
      const node=element("option",label);
      node.value=value;
      return node;
    }));
    if(options.some(([value])=>value===previous))target.value=previous;
  }
  function table(headers,rows){
    const target=element("table"), head=target.createTHead().insertRow();
    for(const text of headers)head.append(element("th",text));
    const body=target.createTBody();
    for(const cells of rows){
      const line=body.insertRow();
      for(const value of cells){
        const cell=line.insertCell();
        if(value instanceof Node)cell.append(value);
        else cell.textContent=String(value??"");
      }
    }
    const scroll=element("div",null,"table-scroll");
    scroll.append(target);
    return scroll;
  }
  function barTrack(value,color){
    const wrap=element("span");
    const track=element("span",null,"pipe-track");
    const fill=element("i");
    fill.style.width=Math.max(0,Math.min(100,value||0)).toFixed(1)+"%";
    if(color)fill.style.background=color;
    track.append(fill);
    wrap.append(track,element("span",pct(value)));
    return wrap;
  }
  const keyOf=row=>row.semantic?.atoms.join("+")||(row.semantic?"__UNKNOWN__":"__CONTEXT__");
  const labelOf=row=>labels[keyOf(row)];
  const familyOf=row=>row.semantic?(mode==="layer"?row.semantic.owningLayerFamily??row.semantic.canonicalFamily:row.semantic.canonicalFamily):"__CONTEXT__";
  const familyLabel=id=>labels["family:"+id]??labels[id]??labels.__UNKNOWN__;
  const familyKindMap=new Map((ontology?.families??[]).map(f=>[f.id,f.kind]));
  const timing=row=>row.semantic?.us??0;
  const physicalPhase=()=>physical?.[phase]??null;
  const boundFor=row=>annotations[row.id]?.bound||physicalPhase()?.boundLabels?.[row.id]||row.suggestedBound||"未标记";
  const cacheOf=row=>row.cache||physicalPhase()?.derivedCaches?.[row.id]||null;
  const PIPE_SPECS=[
    ["aic_mac_ratio","aic","AIC MAC"],["aic_mte1_ratio","aic","AIC MTE1"],["aic_mte2_ratio","aic","AIC MTE2"],
    ["aic_mte3_ratio","aic","AIC MTE3"],["aic_fixpipe_ratio","aic","AIC Fixpipe"],["aic_scalar_ratio","aic","AIC Scalar"],
    ["aiv_vec_ratio","aiv","AIV Vector"],["aiv_mte2_ratio","aiv","AIV MTE2"],["aiv_mte3_ratio","aiv","AIV MTE3"],["aiv_scalar_ratio","aiv","AIV Scalar"],
  ];
  const readNum=(obj,k)=>{const v=obj?.[k];const n=v==null||v===""?NaN:Number(v);return Number.isFinite(n)?n:null;};
  const normRatio=v=>v==null||v<0?null:v<=1.0001?Math.min(1,v):v<=100.01?v/100:null;
  function activePipes(row){
    const p=row.pmu??{};
    const aicT=readNum(p,"aicore_time(us)"),aivT=readNum(p,"aiv_time(us)"),waitT=readNum(p,"Wait Time(us)");
    const hasAic=aicT!=null&&aicT>0,hasAiv=aivT!=null&&aivT>0;
    const list=[];
    for(const [k,side,label] of PIPE_SPECS){
      if(side==="aic"?!hasAic:!hasAiv)continue;
      const r=normRatio(readNum(p,k));
      if(r!=null)list.push({key:k,side,label,ratio:r,timeUs:readNum(p,k.replace("_ratio","_time(us)"))});
    }
    return {aicT,aivT,waitT,hasAic,hasAiv,list};
  }
  function weightedGroupPipes(rows){
    const acc=new Map(PIPE_SPECS.map(([k,side,label])=>[k,{key:k,side,label,w:0,t:0,n:0}]));
    let total=0;
    for(const r of rows){
      if(r.partial)continue;
      total++;
      const p=r.pmu??{},aicT=readNum(p,"aicore_time(us)"),aivT=readNum(p,"aiv_time(us)");
      for(const [k,side] of PIPE_SPECS){
        const st=side==="aic"?aicT:aivT;
        if(st==null||st<=0)continue;
        const val=normRatio(readNum(p,k));
        if(val==null)continue;
        const s=acc.get(k);s.w+=val*st;s.t+=st;s.n++;
      }
    }
    const out={};
    for(const [k,s] of acc)out[k]={label:s.label,side:s.side,value:s.t>0?s.w/s.t:null,sideUs:s.t,n:s.n,total};
    return out;
  }
  const fmtRatio=(v)=>v==null?"—":num2.format(v*100)+"%";
  function physicalTuple(row){
    const ph=physicalPhase();
    const t=ph?.rows?.[row.id];
    if(!Array.isArray(t))return null;
    const [mfu,mbu,bwGBps,flops,bytes,tplIdx,flags,boundIdx,occPct,activePct]=t;
    const commPayload=Boolean(flags&16);
    return {
      mfu,mbu,bwGBps,modelOps:flops,logicalBytes:commPayload?null:bytes,remoteTxBytes:commPayload?bytes:null,
      formula:tplIdx>=0?ph.formulaTemplates?.[tplIdx]:undefined,
      conditional:Boolean(flags&1),vectorEquivalent:Boolean(flags&2),poolExcluded:Boolean(flags&4),l2UbReuse:Boolean(flags&8),commPayload,
      boundState:ph.boundStates?.[boundIdx],occPct,activePct,
      freqLabel:ph.hardware?.freqLabel,
    };
  }
  const currentRows=()=>byPhase.get(phase);
  const tally=rows=>rows.reduce((sum,row)=>sum+timing(row),0);
  const getJsonTree=value=>JSON.stringify(value,null,2);
  const properties=value=>value&&typeof value==="object"?Object.entries(value):[];
  const nonempty=object=>properties(object).length>0;
  const quantile=(sorted,q)=>sorted.length?sorted[Math.min(sorted.length-1,Math.max(0,Math.ceil(sorted.length*q)-1))]:0;
  const unionUs=rows=>{
    const ivs=rows.filter(r=>r.coordinate.start!=null&&r.coordinate.duration>0)
      .map(r=>[r.coordinate.start,r.coordinate.start+r.coordinate.duration]).sort((a,b)=>a[0]-b[0]);
    if(!ivs.length)return null;
    let total=0,[s,e]=ivs[0];
    for(let i=1;i<ivs.length;i++){
      if(ivs[i][0]<=e)e=Math.max(e,ivs[i][1]);
      else{total+=e-s;[s,e]=ivs[i];}
    }
    return total+(e-s);
  };

  const utilization=()=>evidence.utilization?.[phase]??evidence.utilization;
  function rawUtilization(row){
    const source=utilization();
    if(source&&(!source.phase||source.phase===phase)){
      const direct=source.rows?.[row.id];
      if(direct)return direct;
      const legacy=source.rows?.[row.sourceRow];
      if(legacy&&legacy.type===(row.type||row.operator)&&Number.isFinite(legacy.durationNs)){
        const duration=Number(row.durationNs??(Number.isFinite(row.operatorUs)?row.operatorUs*1000:NaN));
        if(Number.isFinite(duration)&&Math.abs(legacy.durationNs-duration)<1)return legacy;
      }
    }
    const derived=physicalTuple(row);
    if(derived&&(derived.mfu!=null||derived.mbu!=null||derived.commPayload))return derived;
    return undefined;
  }

  function collectCoordinates(raw){
    const ns=value=>typeof value==="string"&&/^\d+$/.test(value)?BigInt(value):null;
    const earliest=raw.reduce((min,row)=>{
      const value=ns(row.startNs);
      return value!==null&&(min===null||value<min)?value:min;
    },null);
    const paired=raw.find(row=>Number.isFinite(row.startUs)&&ns(row.startNs)!==null);
    const anchor=paired?ns(paired.startNs):earliest, offset=paired?.startUs??0;
    return new Map(raw.map(row=>{
      const rawStart=ns(row.startNs), rawDuration=ns(row.durationNs);
      const start=Number.isFinite(row.startUs)?row.startUs:
        rawStart!==null&&anchor!==null?offset+Number(rawStart-anchor)/1000:null;
      const duration=Number.isFinite(row.durationUs)?row.durationUs:
        rawDuration!==null?Number(rawDuration)/1000:null;
      return [row.id,{start,duration}];
    }));
  }

  function scopedRows(){
    const source=currentRows();
    const coords=collectCoordinates(source.rows);
    return source.rows.flatMap(row=>{
      const semantic=source.semantic.get(row.id);
      const domain=semantic?.executionScope??"periphery";
      if(scope!=="all"&&scope!==domain)return [];
      return [{...row,semantic,domain,coordinate:coords.get(row.id)}];
    });
  }

  function captureWindowMetadata(){
    const source=data.windows?.[phase]??data.window;
    const rows=currentRows().rows;
    const ir=projections[phase];
    const phaseLabel=phase==="P"?"Prefill · P":"Decode · D";
    get("capture-meta").textContent=[ontology?.displayName||run.modelId,run.hardware||data.hardware,run.workload,run.originalName,phaseLabel].filter(Boolean).join(" · ");
    const physHw=physicalPhase()?.hardware;
    const tags=[
      ontology?.displayName||run.modelId,
      run.hardware||data.hardware||"未知硬件",
      phaseLabel,
      ...(physHw?.effectiveFreqMHz?[physHw.effectiveFreqMHz+" MHz · "+physHw.freqLabel]:[]),
      "本体 "+ir.ontologyVersion,
      "规则 "+ir.rulePackVersion,
      "映射覆盖 "+pct(ir.coverage.mappedTimePct),
      "守恒 "+(ir.conservation.passed?"PASS":"FAIL"),
    ];
    get("heroBadges").replaceChildren(...tags.map(t=>element("span",t,"tag")));
    const mtpUs=ir.views.mtp?.totalUs??0;
    const notice=get("scopeNotice");
    if(scope==="main"&&mtpUs>0)notice.textContent="主模型视图（已隔离 MTP "+elapsed(mtpUs)+"）";
    else if(scope==="mtp")notice.textContent="MTP 投机执行域";
    else if(scope==="all"&&mtpUs>0)notice.textContent="全部执行域（含主模型 + MTP + 外围）";
    else notice.textContent="";

    get("scopeCallout").textContent="本报告采用冻结参考版式与统一语义引擎（SSOT）确定性编译："+
      "默认按「所属计算层」将层内辅助/胶水/通信算子计入对应计算块，支持顶栏一键切换「按本体职责」纯算子对标。"+
      (source?.description?" 窗口说明："+source.description:"");

    const report=[
      ["模型与本体",(ontology?.displayName||run.modelId)+" · "+ir.ontologyVersion],
      ["硬件与规则包",(run.hardware||data.hardware||"未记录")+" · "+ir.rulePackVersion],
      ["原始采集",run.originalName??"缺测"],["源文件 SHA-256",sourceSha256??"未提供"],
      ["锁窗输入 SHA-256",inputSha256],["本体 SHA-256",ontologySha256],["规则包 SHA-256",ruleSha256[phase]],
      ["窗口",source?.description??data.basis??"未提供时窗说明"],["锁定记录数",rows.length],
    ];
    if(Number.isFinite(source?.spanUs))report.push(["锁窗跨度",elapsed(source.spanUs)]);
    get("sourceEvidence").replaceChildren(table(["来源与版本","记录"],report));
    const marked=Object.entries(annotations).filter(([id,annotation])=>byId.get(id)?.phase===phase&&
      (annotation.action||annotation.note||annotation.bound));
    const grouped=groups.filter(group=>group.phase===phase);
    const annotationRows=marked.map(([id,a])=>[button(id,()=>jump(id)),a.action??"未标记",a.bound??"未标记",a.note??""]);
    get("annotationEvidence").replaceChildren(element("h3","已保存标注与关联组"),
      ...(annotationRows.length?[table(["调用","处理","Bound","备注"],annotationRows)]:[element("p","没有已保存的单行标注。","note")]));
    if(grouped.length)get("annotationEvidence").append(table(["关联组","调用","登记优化后核时"],grouped.map(group=>[
      group.name,group.rowIds?.join(" · ")??"",elapsed(group.optimizedUs),
    ])));
    const notes=evidence.diagnosisNotes?.[phase]??evidence.diagnosisNotes;
    get("diagnosis").replaceChildren(element("h3","登记诊断证据"),notes==null
      ?element("p","没有随采集提供额外诊断条目。","note")
      :element("pre",typeof notes==="string"?notes:getJsonTree(notes)));
  }

  function familyCards(){
    const active=projections[phase].views[scope];
    const running=active[mode];
    const breakdown=Object.entries(running).sort(([a],[b])=>familyLabel(a).order-familyLabel(b).order);
    const ignored=projections[phase].conservation;
    const semRows=scoped.filter(r=>r.semantic);
    const activeUnion=unionUs(semRows);
    const inLayerAuxUs=semRows.filter(r=>r.semantic.owningLayerFamily&&r.semantic.canonicalFamily!==r.semantic.owningLayerFamily).reduce((s,r)=>s+timing(r),0);
    const layerCount=new Set(semRows.filter(r=>r.semantic.layerId).map(r=>(r.ppRankLabel??r.deviceId??"")+"\x1f"+r.semantic.layerId)).size;
    get("summary").replaceChildren(...[
      ["有效核时 Σ",elapsed(active.totalUs)],
      ["活跃并集 union",activeUnion!=null?elapsed(activeUnion):"缺测"],
      ["有效调用次数",fmt(semRows.reduce((sum,row)=>sum+row.semantic.calls,0))],
      ["识别物理层数",layerCount?fmt(layerCount)+" 层":"—"],
      ["层内辅助/胶水/通信",elapsed(inLayerAuxUs)+" ("+pct(active.totalUs?100*inLayerAuxUs/active.totalUs:0)+")"],
      ["排除执行上下文",fmt(ignored.ignoredContextCount)+" 条 · "+elapsed(ignored.ignoredContextUs)],
    ].map(([caption,value])=>{
      const item=element("div");item.append(element("strong",value),element("span",caption));return item;
    }));
    get("summary").dataset.totalUs=String(active.totalUs);

    const bar=get("stageBar");
    bar.replaceChildren(...breakdown.filter(([,us])=>us>0).map(([id,us])=>{
      const label=familyLabel(id), share=active.totalUs?100*us/active.totalUs:0;
      const seg=button("",()=>{
        get("family").value=get("family").value===id?"":id;
        get("query").value="";get("cacheFilter").value="";get("contexts").checked=false;
        refreshRows();familyCards();
        get("timelineSection").scrollIntoView({behavior:"smooth",block:"start"});
      });
      seg.style.width=share.toFixed(4)+"%";
      seg.style.background=colors[label.colorToken]??colors.neutral;
      seg.title=(label.familyLabel??"未归属")+" · "+elapsed(us)+" ("+pct(share)+")";
      return seg;
    }));

    families=[["","全部语义阶段"],...breakdown.map(([id])=>[id,familyLabel(id).familyLabel??"未归属"])];
    settings("family",families);
    settings("hotScope",[["","全部语义阶段"],...breakdown.map(([id])=>[id,familyLabel(id).familyLabel??"未归属"])]);
    const activeFam=get("family").value;
    get("families").replaceChildren(...breakdown.map(([id,us])=>{
      const label=familyLabel(id), text=label.familyLabel??"未归属";
      const share=active.totalUs?100*us/active.totalUs:0;
      const famRows=semRows.filter(r=>familyOf(r)===id);
      const famCalls=famRows.reduce((s,r)=>s+r.semantic.calls,0);
      const auxUs=mode==="layer"?famRows.filter(r=>r.semantic.canonicalFamily!==id).reduce((s,r)=>s+timing(r),0):0;
      const card=button("",()=>{
        get("family").value=get("family").value===id?"":id;
        get("query").value="";get("cacheFilter").value="";get("contexts").checked=false;
        refreshRows();familyCards();
      },"family-card"+(activeFam===id?" active-card":""));
      card.dataset.family=id;card.dataset.us=String(us);card.dataset.color=label.colorToken??"neutral";
      const head=element("div",null,"fc-head");
      head.append(element("span",text),element("span",elapsed(us)));
      const meta=element("div",pct(share)+" · "+fmt(famCalls)+" 次调用"+(auxUs>0?" · 含辅助 "+elapsed(auxUs):""),"fc-meta");
      card.append(head,meta);
      return card;
    }));

    // 02 · Primary classification table + occupancy SVG
    const catLabels={compute:"计算算子",layout:"布局 / 元数据 / 搬运",comm:"显式 HCCL 逻辑通信",transfer:"跨实例传输",scheduler:"排除执行上下文"};
    const byCat=new Map();
    for(const r of scoped){
      const c=r.semantic?(r.category||"compute"):"scheduler";
      const cur=byCat.get(c)??{cat:c,calls:0,us:0};
      cur.calls+=r.semantic?r.semantic.calls:1;
      cur.us+=r.semantic?timing(r):(r.coordinate.duration??0);
      byCat.set(c,cur);
    }
    const catRows=[...byCat.values()].sort((a,b)=>b.us-a.us);
    get("classStats").replaceChildren(table(["主分类（互斥）","调用数","累计时长","有效核时占比"],catRows.map(c=>[
      catLabels[c.cat]??c.cat, fmt(c.calls), elapsed(c.us),
      c.cat==="scheduler"?"不计入有效分母":barTrack(active.totalUs?100*c.us/active.totalUs:0),
    ])));

    // Occupancy strip SVG
    const timedSem=semRows.filter(r=>r.coordinate.start!=null&&r.coordinate.duration>0);
    const occ=get("occupancy");
    if(timedSem.length){
      const minT=timedSem.reduce((m,r)=>Math.min(m,r.coordinate.start),Infinity);
      const maxT=timedSem.reduce((m,r)=>Math.max(m,r.coordinate.start+r.coordinate.duration),-Infinity);
      const span=Math.max(1,maxT-minT), W=1160, H=54;
      const svg=svgNode("svg",{viewBox:`0 0 ${W} ${H}`,width:W,height:H,role:"img","aria-label":"全窗口占用总览"});
      svg.append(svgNode("rect",{x:0,y:0,width:W,height:H,fill:"#f4f7fb"}));
      for(const r of timedSem){
        const x1=16+(r.coordinate.start-minT)/span*(W-32);
        const w=Math.max(1,(r.coordinate.duration/span)*(W-32));
        svg.append(svgNode("rect",{x:x1,y:12,width:w,height:26,fill:colors[familyLabel(familyOf(r)).colorToken]??colors.neutral,opacity:0.88}));
      }
      svg.append(svgNode("text",{x:16,y:50,"font-size":11,fill:"#526579"},"0"));
      svg.append(svgNode("text",{x:W-16,y:50,"font-size":11,fill:"#526579","text-anchor":"end"},"窗口跨度 "+elapsed(span)));
      occ.replaceChildren(svg);
    }else{
      occ.replaceChildren(element("p","当前窗口缺少设备时标，无法绘制占用总览。","note"));
    }

    // 03 · Physical layer-type accounting table
    const byLayer=new Map();
    for(const row of semRows){
      const lid=row.semantic.layerId;
      if(!lid)continue;
      const lkey=(row.ppRankLabel??row.deviceId??"")+"\x1f"+lid;
      const entry=byLayer.get(lkey)??{key:lkey,layerId:lid,rank:row.ppRankLabel??row.deviceId??"",layerType:row.layerType||familyLabel(familyOf(row)).familyLabel||"物理层",us:0,calls:0,rows:[]};
      entry.us+=timing(row);entry.calls+=row.semantic.calls;entry.rows.push(row);
      byLayer.set(lkey,entry);
    }
    const byType=new Map();
    for(const item of byLayer.values()){
      const grp=byType.get(item.layerType)??{type:item.layerType,layers:[],us:0,calls:0};
      grp.layers.push(item);grp.us+=item.us;grp.calls+=item.calls;
      byType.set(item.layerType,grp);
    }
    const typeList=[...byType.values()].sort((a,b)=>b.us-a.us);
    get("cycleBasis").textContent="按物理层类型汇总本执行域完整周期：累计核时 Σ = "+elapsed(active.totalUs)+
      (activeUnion!=null?"，设备活跃并集 union = "+elapsed(activeUnion):"")+"，识别 "+fmt(byLayer.size)+" 个完整物理层。点击代表层按钮可直接缩放时间线并查看逐算子流水线。";
    get("layerAccounting").replaceChildren(typeList.length
      ?table(["物理层类型","层数","累计核时","占本域比例","均层耗时","p50 / p95 每层","调用数","代表层跳转"],typeList.map(g=>{
        const sorted=g.layers.map(l=>l.us).sort((a,b)=>a-b);
        const rep=g.layers[Math.floor(g.layers.length/2)];
        const repKey=JSON.stringify([rep.rank,rep.layerId]);
        return [
          g.type, fmt(g.layers.length)+" 层", elapsed(g.us),
          barTrack(active.totalUs?100*g.us/active.totalUs:0),
          elapsed(g.us/g.layers.length),
          elapsed(quantile(sorted,0.5))+" / "+elapsed(quantile(sorted,0.95)),
          fmt(g.calls),
          button("定位 "+rep.layerId,()=>{
            const winId="layer:"+repKey;
            if(windows.some(w=>w.id===winId)){activeWindowId=winId;renderWindowShortcuts();prepareTimeline();}
            get("layer").value=repKey;flowGraph();
            get("timelineSection").scrollIntoView({behavior:"smooth",block:"start"});
          }),
        ];
      }))
      :element("p","当前执行域无完整物理层归类（如纯外围或热点汇总表）。","note"));
  }

  function buildWindows(){
    const semRows=scoped.filter(r=>r.semantic);
    const list=[{id:"cycle",label:"完整周期（全部）",rows:scoped}];
    const computeBlocks=(ontology?.families??[]).filter(f=>f.kind==="compute_block").sort((a,b)=>a.order-b.order);
    const seenLayer=new Set();
    for(const block of computeBlocks){
      const byLid=new Map();
      for(const r of semRows){
        if(familyOf(r)!==block.id||!r.semantic.layerId)continue;
        const k=JSON.stringify([r.ppRankLabel??r.deviceId??"",r.semantic.layerId]);
        const arr=byLid.get(k)??[];arr.push(r);byLid.set(k,arr);
      }
      const entries=[...byLid.entries()];
      if(!entries.length)continue;
      const [repKey,repRows]=entries[Math.floor(entries.length/2)];
      const wid="block:"+block.id;
      list.push({id:wid,label:"代表 "+block.label+"（"+repRows[0].semantic.layerId+"）",rows:repRows});
      if(!seenLayer.has(repKey)){
        seenLayer.add(repKey);
        const fullLayer=scoped.filter(r=>r.semantic?.layerId&&JSON.stringify([r.ppRankLabel??r.deviceId??"",r.semantic.layerId])===repKey);
        list.push({id:"layer:"+repKey,label:"完整层 · "+repRows[0].semantic.layerId,rows:fullLayer});
      }
    }
    windows=list;
    if(!windows.some(w=>w.id===activeWindowId))activeWindowId="cycle";
    settings("window",windows.map(w=>[w.id,w.label]),false);
    get("window").value=activeWindowId;
    renderWindowShortcuts();
  }

  function renderWindowShortcuts(){
    get("shortcuts").replaceChildren(...windows.slice(0,9).map(w=>button(w.label,()=>{
      activeWindowId=w.id;get("window").value=w.id;get("zoom").value="1";get("pan").value="0";
      renderWindowShortcuts();prepareTimeline();
    },"shortcut"+(w.id===activeWindowId?" active":""))));
  }

  function renderModuleSections(){
    const active=projections[phase].views[scope];
    const semRows=scoped.filter(r=>r.semantic);
    const computeBlocks=(ontology?.families??[]).filter(f=>f.kind==="compute_block").sort((a,b)=>a.order-b.order);
    const sections=[];
    let secNum=4;
    for(const block of computeBlocks){
      const rows=semRows.filter(r=>familyOf(r)===block.id);
      if(!rows.length)continue;
      const total=tally(rows);
      const calls=rows.reduce((s,r)=>s+r.semantic.calls,0);
      const layers=new Set(rows.filter(r=>r.semantic.layerId).map(r=>(r.ppRankLabel??r.deviceId??"")+"\x1f"+r.semantic.layerId)).size;
      const coreUs=rows.filter(r=>r.semantic.canonicalFamily===block.id).reduce((s,r)=>s+timing(r),0);
      const auxUs=total-coreUs;
      const sec=element("section");
      const numStr=String(secNum++).padStart(2,"0");
      sec.append(element("h2",`${numStr} · ${block.label} 模块逐子阶段拆解`));
      const intro=element("div",`${block.label} 合计有效核时 ${elapsed(total)}（占当前执行域 ${pct(active.totalUs?100*total/active.totalUs:0)}），覆盖 ${layers?fmt(layers)+" 层 / ":""}${fmt(calls)} 次调用；纯本体计算 ${elapsed(coreUs)}`+
        (auxUs>0?`，层内辅助/胶水/通信 ${elapsed(auxUs)}（${pct(100*auxUs/total)}）`:"")+"。","callout");
      sec.append(intro);

      // 3-column .flow .node cards matching original locked-format aesthetic
      const bySub=new Map();
      for(const r of rows){
        const isAux=r.semantic.canonicalFamily!==block.id;
        const subTitle=(isAux?"["+familyLabel(r.semantic.canonicalFamily).familyLabel+"] ":"")+(labelOf(r)?.title??"未归属");
        const cur=bySub.get(subTitle)??{title:subTitle,us:0,calls:0,ops:new Map(),sample:r};
        cur.us+=timing(r);cur.calls+=r.semantic.calls;
        cur.ops.set(name(r),(cur.ops.get(name(r))??0)+timing(r));
        if(timing(r)>timing(cur.sample))cur.sample=r;
        bySub.set(subTitle,cur);
      }
      const subCards=[...bySub.values()].sort((a,b)=>b.us-a.us);
      const flow=element("div",null,"flow");
      for(const s of subCards){
        const node=element("div",null,"node");
        node.dataset.color=block.colorToken??"neutral";
        const topOps=[...s.ops.entries()].sort((a,b)=>b[1]-a[1]).slice(0,3).map(([k,v])=>k+" ("+elapsed(v)+")").join(" · ");
        node.append(
          element("b",s.title+" · "+elapsed(s.us)+" ("+pct(total?100*s.us/total:0)+")"),
          element("span",topOps),
          element("small","调用 "+fmt(s.calls)+" 次 · 代表样本 "+s.sample.id),
        );
        node.append(button("定位代表调用",()=>jump(s.sample.id)));
        flow.append(node);
      }
      sec.append(flow);
      sections.push(sec);
    }
    get("modules").replaceChildren(...sections);
  }

  function renderInsights(){
    const active=projections[phase].views[scope];
    const semRows=scoped.filter(r=>r.semantic);
    const total=active.totalUs||1;
    const stages=Object.entries(active[mode]).sort((a,b)=>b[1]-a[1]).slice(0,5);
    const glueRows=semRows.filter(r=>r.semantic.owningLayerFamily&&familyKindMap.get(r.semantic.canonicalFamily)==="framework");
    const commRows=semRows.filter(r=>familyKindMap.get(r.semantic.canonicalFamily)==="comm");
    const glueUs=tally(glueRows), commUs=tally(commRows);
    const byGlue=new Map();
    for(const r of glueRows)byGlue.set(name(r),(byGlue.get(name(r))??0)+timing(r));
    const topGlue=[...byGlue.entries()].sort((a,b)=>b[1]-a[1]).slice(0,5);
    const rows=[
      ...stages.map(([id,us],i)=>["Top "+(i+1)+" 耗时阶段",familyLabel(id).familyLabel??id,elapsed(us),pct(100*us/total),"优先核对代表层与热点表定位关键路径"]),
      ["层内胶水税","层内框架基础算子",elapsed(glueUs),pct(100*glueUs/total),topGlue.length?"Top 胶水："+topGlue.map(([k,v])=>k+"("+elapsed(v)+")").join("、"):"无显著层内胶水"],
      ["并行通信开销","HCCL 逻辑通信",elapsed(commUs),pct(100*commUs/total),"共 "+fmt(commRows.length)+" 次调用，评估算通重叠与集合通信合并"],
    ];
    get("insightsBody").replaceChildren(table(["优化维度","对象","有效核时","本域占比","分析依据与建议"],rows));
  }

  function csvEscape(v){
    const s=String(v??"");
    return /[",\r\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;
  }
  function downloadText(filename,text,mime){
    const url=URL.createObjectURL(new Blob([text],{type:mime}));
    const link=element("a");
    link.href=url;link.download=filename;link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  function labelInk(hex){
    const m=/^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex||"");
    if(!m)return "#fff";
    const [r,g,b]=[1,2,3].map(i=>parseInt(m[i],16)/255).map(c=>c<=0.04045?c/12.92:((c+0.055)/1.055)**2.4);
    return (0.2126*r+0.7152*g+0.0722*b)>0.179?"#0f172a":"#fff";
  }

  function refreshRows(resetPage=true){
    if(resetPage)page=0;
    const family=get("family").value, substage=get("stageFilter")?.value||"", cache=get("cacheFilter").value;
    const search=get("query").value.toLowerCase().trim(), candOnly=Boolean(get("candidatesOnly")?.checked);
    const curWin=windows.find(w=>w.id===activeWindowId);
    const base=curWin?curWin.rows:scoped;
    filtered=base.filter(row=>{
      if(!row.semantic&&!get("contexts").checked)return false;
      if(family&&familyOf(row)!==family)return false;
      if(substage&&keyOf(row)!==substage)return false;
      if(cache&&cacheKey(row)!==cache)return false;
      if(candOnly&&boundFor(row)==="未标记"&&!annotations[row.id])return false;
      return !search||[row.id,name(row),familyLabel(familyOf(row)).familyLabel,labelOf(row)?.title,
        getJsonTree(row.shape??{}),annotations[row.id]?.note].some(value=>String(value??"").toLowerCase().includes(search));
    });
    renderRows();
  }

  function statusFor(row){
    const view=familyLabel(familyOf(row));
    const tag=element("span",view.familyLabel??"未归属","badge");
    tag.dataset.color=view.colorToken??"neutral";
    return tag;
  }

  function renderRows(){
    const pages=Math.max(1,Math.ceil(filtered.length/pageSize));
    page=Math.min(Math.max(0,page),pages-1);
    const body=get("rows");
    const fragment=document.createDocumentFragment();
    for(const row of filtered.slice(page*pageSize,(page+1)*pageSize)){
      const line=element("tr");
      line.dataset.id=row.id;line.dataset.us=String(timing(row));line.dataset.family=familyOf(row);
      if(selected===row.id)line.className="active-row";
      const stage=element("div");
      const subText=(mode==="layer"&&row.semantic&&row.semantic.canonicalFamily!==familyOf(row)
        ?"["+familyLabel(row.semantic.canonicalFamily).familyLabel+"] ":"")+(labelOf(row)?.title??"未归属");
      stage.append(statusFor(row),element("span",subText,"substage"));
      const ap=activePipes(row);
      const macR=ap.list.find(x=>x.key==="aic_mac_ratio")?.ratio;
      const vecR=ap.list.find(x=>x.key==="aiv_vec_ratio")?.ratio;
      const m2c=ap.list.find(x=>x.key==="aic_mte2_ratio")?.ratio;
      const m2v=ap.list.find(x=>x.key==="aiv_mte2_ratio")?.ratio;
      const pipeCell=element("div");
      if(ap.hasAic||ap.hasAiv){
        pipeCell.append(element("small","C "+fmtRatio(macR)+" · V "+fmtRatio(vecR)),element("div"),element("small","M2 "+fmtRatio(m2c)+" / "+fmtRatio(m2v)));
      }else pipeCell.textContent="—";
      const ru=rawUtilization(row);
      const uCell=ru?.commPayload
        ?"N/A · 远端 "+(Number.isFinite(ru.bwGBps)?fmt(ru.bwGBps)+" GB/s":"—")
        :ru&&(Number.isFinite(ru.mfu)||Number.isFinite(ru.mbu))?(Number.isFinite(ru.mfu)?pct(ru.mfu):"N/A")+" / "+(Number.isFinite(ru.mbu)?pct(ru.mbu):"N/A"):"—";
      const columns=[button(row.id,()=>selectRow(row.id)),name(row),stage,
        elapsedUs(row.coordinate.start),elapsedUs(row.coordinate.duration),elapsedUs(timing(row)),pipeCell,uCell,boundFor(row)];
      for(const value of columns){
        const cell=line.insertCell();
        if(value instanceof Node)cell.append(value);else cell.textContent=value;
      }
      const stream=row.stream??row.lane;
      if(stream!=null&&stream!=="")line.cells[0].append(element("small","Stream "+stream+(row.semantic?.layerId?" · "+row.semantic.layerId:"")));
      line.addEventListener("dblclick",()=>selectRow(row.id,true));
      fragment.append(line);
    }
    body.replaceChildren(fragment);
    get("rowsSummary").textContent=fmt(filtered.length)+" 条记录 · 有效核时 "+elapsed(tally(filtered));
    get("rowsSummary").dataset.us=String(tally(filtered));
    get("rowsSummary").dataset.count=String(filtered.length);
    get("page").textContent=(page+1)+" / "+pages;
    get("prev").disabled=page===0;get("next").disabled=page+1===pages;
  }

  function selectRow(id,center=false){
    const row=scoped.find(item=>item.id===id);
    if(!row)return;
    selected=id;
    const section=get("inspector");
    section.dataset.rowId=id;
    const util=rawUtilization(row);
    const pTuple=physicalTuple(row);
    const ap=activePipes(row);
    const utilTags=[util?.conditional?"条件":"",util?.vectorEquivalent?"向量等效":"",util?.l2UbReuse?"片上L2/UB复用":"",util?.poolExcluded?"全局池已拦截":""].filter(Boolean);
    const grid=element("div",null,"inspector-grid");
    const left=element("div");
    left.append(table(["时间与语义归属","数值"],[
      ["起始时标",elapsedUs(row.coordinate.start)],["设备时长",elapsedUs(row.coordinate.duration)],
      ["窗口贡献核时",elapsedUs(timing(row))],["执行域",({"main":"主模型","mtp":"MTP 投机","periphery":"外围与上下文"})[row.domain]],
      ["物理层",row.semantic?.layerId??row.layerId??"缺测"],["本体职责",row.semantic?familyLabel(row.semantic.canonicalFamily).familyLabel:"执行上下文"],
      ["所属计算层",row.semantic?.owningLayerFamily?familyLabel(row.semantic.owningLayerFamily).familyLabel:"层外"],
      ["Bound 候选 / 标注",boundFor(row)],
      ...(pTuple?.occPct!=null?[["核占用率 (Core Occupancy)",pct(pTuple.occPct)]]:[]),
      ...(pTuple?.activePct!=null?[["核活跃占比 (Active Share)",pct(pTuple.activePct)]]:[]),
      ...(util?.commPayload
        ?[["远端通信载荷 / 带宽",(util.remoteTxBytes!=null?fmt(util.remoteTxBytes/1e6)+" MB":"—")+(util.bwGBps!=null?" ("+fmt(util.bwGBps)+" GB/s · Cube MFU / HBM MBU = N/A)":"")]]
        :util?[["Cube MFU / 逻辑 HBM MBU",(Number.isFinite(util.mfu)?pct(util.mfu):"N/A")+" / "+(Number.isFinite(util.mbu)?pct(util.mbu):"N/A")+(util.bwGBps!=null?" ("+fmt(util.bwGBps)+" GB/s)":"")+(utilTags.length?" · "+utilTags.join(" / "):"")]]:[]),
    ]));
    const right=element("div");
    if(ap.list.length){
      const pipeBox=element("details");
      pipeBox.open=true;
      const sideMeta=["AIC "+(ap.aicT!=null?fmt(ap.aicT)+" μs":"—"),"AIV "+(ap.aivT!=null?fmt(ap.aivT)+" μs":"—"),"Wait "+(ap.waitT!=null?fmt(ap.waitT)+" μs":"—")].join(" · ");
      pipeBox.append(element("summary","活跃侧 PMU 流水线 Ratio 分布（"+sideMeta+"）"),
        table(["流水线","占比分布","流水线耗时 (μs)"],ap.list.map(p=>[
          p.label,barTrack(p.ratio*100),p.timeUs!=null?fmt(p.timeUs):"—",
        ])));
      right.append(pipeBox);
    }
    if(util?.formula){
      const mathBox=element("details");
      mathBox.open=true;
      const lines=[
        ["估算模板",util.formula],
        ...(util.freqLabel?[["峰值基准",util.freqLabel]]:[]),
        ...(util.modelOps!=null?[[util.vectorEquivalent?"向量等效算术量 (Vector Ops，不计入 Cube MFU)":"有效矩阵算术量 (Cube FLOPs)",fmt(util.modelOps)]]:[]),
        ...(util.logicalBytes!=null?[["逻辑 HBM 访存 (Bytes)",fmt(util.logicalBytes)+" B ("+fmt(util.logicalBytes/1e6)+" MB)"]]:[]),
        ...(util.remoteTxBytes!=null?[["逻辑远端发送载荷 (Remote Tx)",fmt(util.remoteTxBytes)+" B ("+fmt(util.remoteTxBytes/1e6)+" MB)"]]:[]),
        ...(util.bwGBps!=null?[[util.commPayload?"有效远端发送带宽":"等效逻辑带宽",fmt(util.bwGBps)+" GB/s"]]:[]),
      ];
      mathBox.append(element("summary","MFU / 逻辑 MBU 核算依据"),table(["核算项","数值 / 依据"],lines));
      right.append(mathBox);
    }
    const notes=[
      ["输入与输出 Shape",row.shape],["Cache 读写",cacheOf(row)],["原始 PMU",row.pmu],
      ["采集指标",row.metrics],["登记 MFU / MBU 与依据",util],
      ["该类型估算方法",util?.formula??utilization()?.methods?.[row.type??row.operator]],
      ["结构与归属证据",row.evidence??row.semanticInfo],["已保存单行标注",annotations[id]],
    ];
    for(const [caption,value] of notes){
      const detail=element("details");
      if(caption==="输入与输出 Shape"&&nonempty(value))detail.open=true;
      detail.append(element("summary",caption),nonempty(value)||typeof value==="string"
        ?element("pre",typeof value==="string"?value:getJsonTree(value)):element("p","没有随该记录提供。","note"));
      right.append(detail);
    }
    grid.append(left,right);
    section.replaceChildren(element("h3",name(row)+" · "+row.id),
      element("p",familyLabel(familyOf(row)).familyLabel+" · "+(labelOf(row)?.title??"未归属"),"note"),grid);
    if(center&&row.coordinate.start!=null&&timeBound){
      const slider=get("pan");
      const length=timeBound.max-timeBound.min;
      const z=Number(get("zoom").value);
      slider.value=String(Math.max(0,Math.min(1000,((row.coordinate.start-timeBound.min)/length-0.5/z)/(1-1/z||1)*1000)));
      renderTimeline();
    }
    renderRows();
  }

  function jump(id){
    const original=byId.get(id);
    if(!original)return;
    if(original.phase!==phase){phase=original.phase;refreshView();}
    const target=byPhase.get(phase).semantic.get(id);
    if(scope!=="all"&&scope!==(target?.executionScope??"periphery")){
      scope=target?.executionScope??"periphery";refreshView();
    }
    if(activeWindowId!=="cycle"&&!windows.find(w=>w.id===activeWindowId)?.rows.some(r=>r.id===id)){
      activeWindowId="cycle";get("window").value="cycle";renderWindowShortcuts();prepareTimeline();
    }
    get("query").value="";get("family").value="";get("cacheFilter").value="";
    if(get("stageFilter"))get("stageFilter").value="";
    if(get("candidatesOnly"))get("candidatesOnly").checked=false;
    if(!target)get("contexts").checked=true;
    refreshRows();
    const index=filtered.findIndex(row=>row.id===id);
    if(index!==-1)page=Math.floor(index/pageSize);
    selectRow(id,true);
    get("inspector").scrollIntoView({block:"nearest"});
  }

  function prepareTimeline(){
    const curWin=windows.find(w=>w.id===activeWindowId);
    const winRows=curWin?curWin.rows:scoped;
    const timed=winRows.filter(row=>row.coordinate.start!==null&&row.coordinate.duration!==null&&row.coordinate.duration>=0&&
      row.stream!=null&&row.stream!=="");
    timelineRows=timed;
    timelineIndex=new Map();
    for(const row of timed){
      const rank=row.ppRankLabel??row.deviceId;
      const key=rank==null?"Stream "+row.stream:String(rank)+" · Stream "+row.stream;
      const list=timelineIndex.get(key)??[];
      list.push(row);timelineIndex.set(key,list);
    }
    const min=timed.reduce((n,row)=>Math.min(n,row.coordinate.start),Infinity);
    const max=timed.reduce((n,row)=>Math.max(n,row.coordinate.start+row.coordinate.duration),-Infinity);
    timeBound=Number.isFinite(min)?{min,max:Math.max(min+1,max)}:undefined;
    const winSem=winRows.filter(r=>r.semantic);
    const winUnion=unionUs(winSem);
    const winSum=tally(winSem);
    const spanUs=timeBound?timeBound.max-timeBound.min:null;
    get("windowMetrics").replaceChildren(...[
      ["当前窗口",curWin?.label??"完整周期"],
      ["窗口跨度",spanUs!=null?elapsed(spanUs):"缺测"],
      ["活动 union",winUnion!=null?elapsed(winUnion):"缺测"],
      ["有效核时 Σ",elapsed(winSum)],
      ["有效调用数",fmt(winSem.reduce((s,r)=>s+r.semantic.calls,0))],
    ].map(([k,v])=>{const d=element("div");d.append(element("b",v),element("span",k));return d;}));

    // Stage interval summary table for current window
    const byStage=new Map();
    for(const r of winSem){
      const f=familyOf(r);
      const cur=byStage.get(f)??{id:f,start:Infinity,end:-Infinity,us:0,calls:0};
      if(r.coordinate.start!=null){
        cur.start=Math.min(cur.start,r.coordinate.start);
        cur.end=Math.max(cur.end,r.coordinate.start+(r.coordinate.duration??0));
      }
      cur.us+=timing(r);cur.calls+=r.semantic.calls;
      byStage.set(f,cur);
    }
    const stRows=[...byStage.values()].sort((a,b)=>familyLabel(a.id).order-familyLabel(b.id).order);
    get("stageTable").replaceChildren(table(["语义阶段","相对起止","跨度","有效核时 Σ","占比","调用数"],stRows.map(s=>[
      familyLabel(s.id).familyLabel??s.id,
      Number.isFinite(s.start)&&timeBound?elapsed(s.start-timeBound.min)+" – "+elapsed(s.end-timeBound.min):"—",
      Number.isFinite(s.start)?elapsed(s.end-s.start):"—",
      elapsed(s.us),pct(winSum?100*s.us/winSum:0),fmt(s.calls),
    ])));

    // Populate substage filter options sorted by ontology order
    const substageKeys=[...new Set(winSem.map(keyOf))].sort((a,b)=>{
      const la=labels[a], lb=labels[b];
      return (la?.order??999)-(lb?.order??999)||a.localeCompare(b);
    });
    if(get("stageFilter")){
      settings("stageFilter",[["","全部子阶段"],...substageKeys.map(k=>[k,(labels[k]?.familyLabel?labels[k].familyLabel+" · ":"")+(labels[k]?.title??k)])]);
    }
    get("timeEvidence").textContent=timed.length
      ?fmt(timed.length)+" 条含设备流和时标 · "+fmt(winRows.length-timed.length)+" 条缺时标或流保留在下方查询表"
      :"缺少可核验的设备时标或流。查询表仍包含锁定窗口内的所有调用。";
    const legendFams=[...new Set(timed.map(familyOf))].sort((a,b)=>familyLabel(a).order-familyLabel(b).order);
    get("timelineLegend").replaceChildren(...legendFams.map(id=>{
      const l=familyLabel(id);
      const item=element("span");
      const sw=element("i",null,"swatch");
      sw.style.background=colors[l.colorToken]??colors.neutral;
      item.append(sw,element("span",l.familyLabel??"未归属"));
      return item;
    }));
    renderTimeline();
    refreshRows();
  }

  function mergeTimeIntervals(ivs){
    if(!ivs.length)return [];
    ivs.sort((a,b)=>a[0]-b[0]);
    const out=[ivs[0].slice()];
    for(let i=1;i<ivs.length;i++){
      const cur=ivs[i], last=out[out.length-1];
      if(cur[0]<=last[1])last[1]=Math.max(last[1],cur[1]);
      else out.push(cur.slice());
    }
    return out;
  }

  function renderTimeline(){
    const plot=get("plot");
    const z=Number(get("zoom").value);
    get("zoomText").textContent=(z>=10?Math.round(z):Number(z.toFixed(1)))+"×";
    get("zoomCopy").disabled=get("zoomReset").disabled=get("zoom").disabled=get("pan").disabled=!timeBound;
    plot.dataset.streams=String(timelineIndex.size);plot.dataset.timedCalls=String(timelineRows.length);
    if(!timeBound){plot.replaceChildren();get("timeRange").textContent="";return;}
    const total=timeBound.max-timeBound.min, span=total/z;
    const left=timeBound.min+(total-span)*Number(get("pan").value)/1000, right=left+span;
    get("timeRange").textContent=elapsed(left-timeBound.min)+" – "+elapsed(right-timeBound.min)+" (跨度 "+elapsed(span)+")";

    // Build substage bands for the current window (sorted by ontology order)
    const bandMap=new Map();
    for(const r of timelineRows){
      if(!r.semantic)continue;
      const k=keyOf(r);
      const b=bandMap.get(k)??{key:k,label:labels[k],ivs:[],us:0};
      b.ivs.push([r.coordinate.start,r.coordinate.start+r.coordinate.duration]);
      b.us+=timing(r);
      bandMap.set(k,b);
    }
    const bands=[...bandMap.values()].sort((a,b)=>(a.label?.order??999)-(b.label?.order??999)||a.key.localeCompare(b.key));
    const width=1180, axis=215, end=1160, laneHeight=28, bandHeight=21, top=34;
    const bandHeaderH=bands.length?28:0;
    const height=top+timelineIndex.size*laneHeight+bandHeaderH+bands.length*bandHeight+14;
    const svg=svgNode("svg",{viewBox:`0 0 ${width} ${height}`,width,height,role:"img","aria-label":"真实设备时间线与语义阶段区间"});
    svg.append(svgNode("rect",{x:0,y:0,width,height,fill:"#f8fbfd"}));
    const x=t=>axis+(t-left)*(end-axis)/span;
    for(let mark=0;mark<=6;mark++){
      const time=left+span*mark/6, px=x(time);
      svg.append(svgNode("line",{x1:px,x2:px,y1:22,y2:height,stroke:"#d2dde6","stroke-dasharray":mark%2?"3,3":""}));
      svg.append(svgNode("text",{x:px,y:15,"font-size":11,fill:"#425a6d","text-anchor":mark===6?"end":"middle"},elapsed(time-timeBound.min)));
    }
    const activeSub=get("stageFilter")?.value||"";
    let lane=0;
    for(const [label,rows] of timelineIndex){
      const y=top+lane*laneHeight;
      if(lane%2===1)svg.append(svgNode("rect",{x:0,y:y-4,width,height:laneHeight,fill:"#eef4f8"}));
      svg.append(svgNode("text",{x:10,y:y+14,"font-size":11.5,"font-weight":600,fill:"#15283f"},label.length>26?label.slice(0,25)+"…":label));
      for(const row of rows){
        const start=row.coordinate.start, endTime=start+row.coordinate.duration;
        if(start>right||endTime<left)continue;
        const x1=x(Math.max(start,left)), x2=x(Math.min(endTime,right)), w=Math.max(1.5,x2-x1);
        const color=colors[familyLabel(familyOf(row)).colorToken]??colors.neutral;
        const dimmed=activeSub&&keyOf(row)!==activeSub;
        const isSel=selected===row.id;
        const rect=svgNode("rect",{x:x1,y:y+1,width:w,height:19,rx:2.5,fill:color,opacity:dimmed?0.22:1,
          stroke:isSel?"#122c48":"none","stroke-width":isSel?2:0,tabindex:0,role:"button",
          "aria-label":row.id+" "+name(row),"data-row-id":row.id});
        rect.append(svgNode("title",{},row.id+" · "+name(row)+" · "+familyLabel(familyOf(row)).familyLabel+" · "+(labelOf(row)?.title??"")+" · "+elapsedUs(row.coordinate.duration)));
        rect.addEventListener("click",()=>jump(row.id));
        rect.addEventListener("keydown",event=>{if(event.key==="Enter"||event.key===" "){event.preventDefault();jump(row.id);}});
        svg.append(rect);
        if(w>36&&!dimmed){
          const maxChars=Math.max(2,Math.floor((w-6)/6.5));
          const raw=name(row);
          const txt=raw.length>maxChars?raw.slice(0,maxChars-1)+"…":raw;
          svg.append(svgNode("text",{x:x1+4,y:y+14,"font-size":10,"font-weight":600,fill:labelInk(color),"pointer-events":"none"},txt));
        }
      }
      lane++;
    }
    if(bands.length){
      const bandTop=top+timelineIndex.size*laneHeight+8;
      svg.append(svgNode("line",{x1:8,x2:end,y1:bandTop,y2:bandTop,stroke:"#cbd8e4"}));
      svg.append(svgNode("text",{x:10,y:bandTop+15,"font-size":11,"font-weight":600,fill:"#425a6d"},"语义阶段区间（浅底=首末跨度，深色=活动区间；点击筛选）"));
      let bi=0;
      for(const b of bands){
        const y=bandTop+bandHeaderH+bi*bandHeight;
        const merged=mergeTimeIntervals(b.ivs);
        const first=merged[0][0], last=merged[merged.length-1][1];
        const color=colors[b.label?.colorToken]??colors.neutral;
        const fam=b.label?.familyLabel||"";
        const shortFam=fam.includes("/")?fam.split("/").pop().trim():(fam.length>4&&/[\u4e00-\u9fff]/.test(fam)?fam.slice(0,2):fam);
        const title=String(b.label?.title||b.key).replace(/（模型子阶段未定位）|\(模型子阶段未定位\)/g,"").trim();
        const cap=(shortFam&&!title.startsWith(shortFam)?shortFam+" · "+title:title);
        const isAct=activeSub===b.key;
        if(isAct)svg.append(svgNode("rect",{x:0,y:y-2,width,height:bandHeight,fill:"#fff5d7"}));
        const lbl=svgNode("text",{x:10,y:y+12,"font-size":10.5,"font-weight":isAct?700:500,fill:isAct?"#122c48":"#334155",style:"cursor:pointer"},cap.length>24?cap.slice(0,23)+"…":cap);
        lbl.append(svgNode("title",{},cap+" · 有效核时 "+elapsed(b.us)));
        lbl.addEventListener("click",()=>{
          if(!get("stageFilter"))return;
          get("stageFilter").value=isAct?"":b.key;
          renderTimeline();refreshRows();
        });
        svg.append(lbl);
        if(last>=left&&first<=right){
          const sx1=x(Math.max(first,left)), sx2=x(Math.min(last,right));
          svg.append(svgNode("rect",{x:sx1,y:y+2,width:Math.max(2,sx2-sx1),height:13,rx:2,fill:color,opacity:0.18}));
          for(const [s,e] of merged){
            if(e<left||s>right)continue;
            const ax1=x(Math.max(s,left)), ax2=x(Math.min(e,right));
            svg.append(svgNode("rect",{x:ax1,y:y+2,width:Math.max(1.5,ax2-ax1),height:13,rx:1.5,fill:color,opacity:activeSub&&!isAct?0.25:0.88}));
          }
        }
        bi++;
      }
    }
    plot.replaceChildren(svg);
  }

  function cacheKey(row){
    const cache=cacheOf(row);
    if(!cache||!cache.access&&!cache.direction&&!cache.object)return "";
    return [cache.object??"未记录对象",cache.access??cache.direction??"方向缺测"].join(" · ");
  }

  function metricSummary(){
    const caches=new Map();let pmu=0, basic=0,mfu=0,mbu=0;
    for(const row of scoped){
      if(!row.semantic)continue;
      const key=cacheKey(row);
      if(key){
        const value=caches.get(key)??[0,0];
        value[0]+=row.semantic.calls;value[1]+=timing(row);
        caches.set(key,value);
      }
      if(nonempty(row.pmu))pmu++;
      if(nonempty(row.metrics))basic++;
      const raw=rawUtilization(row);
      if(Number.isFinite(raw?.mfu))mfu++;
      if(Number.isFinite(raw?.mbu))mbu++;
    }
    settings("cacheFilter",[["","所有 Cache 记录"],...Array.from(caches.keys(),key=>[key,key])]);
    get("cacheEvidence").replaceChildren(caches.size
      ?table(["Cache 对象与读写方向（叠加标签）","调用数","相关整核运行核时"],
        [...caches].map(([key,[calls,us]])=>[key,calls,elapsed(us)]))
      :element("p","该范围缺少 Cache 对象和读写证据。","note"));
    const semCount=scoped.filter(r=>r.semantic).length||1;
    const metrics=[
      ["原始 PMU",pmu,pct(100*pmu/semCount)],
      ["采集指标",basic,pct(100*basic/semCount)],
      ["MFU 估算覆盖",mfu,pct(100*mfu/semCount)],
      ["逻辑 MBU 估算覆盖",mbu,pct(100*mbu/semCount)],
    ];
    const phys=physicalPhase();
    const physHw=phys?.hardware;
    const physSum=phys?.summary;
    const metricEl=get("metricEvidence");
    metricEl.replaceChildren(element("h3","PMU / MFU / MBU 覆盖与单 Rank 硬件峰值"),
      table(["指标维度","覆盖调用数","覆盖率"],metrics.map(([label,count,rate])=>[label,count?fmt(count):"缺测",count?rate:"—"])));
    if(physHw&&physSum){
      metricEl.append(table(["物理微架构与 Roofline 总账（"+physHw.scope+"）","数值"],[
        ["硬件规格",physHw.displayName+" · "+physHw.aicCores+" AIC / "+physHw.aivCores+" AIV · HBM "+fmt(physHw.hbmBandwidthGBps)+" GB/s"],
        ["有效主频与置信度",(physHw.effectiveFreqMHz!=null?fmt(physHw.effectiveFreqMHz)+" MHz":"—")+" · "+physHw.freqLabel+(physHw.throttlingWarning?"（检测到主频波动 >5%）":"")],
        ["主频推导来源",physHw.freqSource],
        ["算子级加权 MFU / 逻辑 MBU",(physSum.weightedMfuPct!=null?pct(physSum.weightedMfuPct):"—")+" / "+(physSum.weightedMbuPct!=null?pct(physSum.weightedMbuPct):"—")+"（核时覆盖 "+pct(physSum.mfuCoveragePct)+" / "+pct(physSum.mbuCoveragePct)+"）"],
        ["架构级最小有效访存 MBU",(physSum.archMinMbuPct!=null?pct(physSum.archMinMbuPct):"—")+(physSum.archMinBwGBps!=null?"（"+fmt(physSum.archMinBwGBps)+" GB/s · 去重总流量 "+fmt(physSum.archMinBytes/1e9)+" GB）":"")],
      ]));
    }
    const source=utilization();
    if(!physHw&&Number.isFinite(source?.hbmBytesPerSecond)){
      metricEl.append(element("p","MBU 核算 HBM 带宽："+fmt(source.hbmBytesPerSecond/1e9)+" GB/s。","note"));
    }
    const hw=evidence.hardware?.[phase]??evidence.hardware;
    if(nonempty(hw)){
      const hardware=element("details");
      hardware.append(element("summary","已登记设备与峰值证据"),element("pre",getJsonTree(hw)));
      metricEl.append(hardware);
    }
  }

  function flowGraph(){
    const layer=get("layer").value, rows=scoped.filter(row=>physicalLayer(row)===layer);
    const target=get("flowGraph"), stats=get("layerStats");
    if(!rows.length){target.replaceChildren(element("p","该范围缺少可验证的完整物理层。","note"));stats.textContent="";return;}
    rows.sort((a,b)=>(a.coordinate.start??Infinity)-(b.coordinate.start??Infinity));
    const layerTotal=tally(rows);
    target.dataset.layer=rows[0].semantic.layerId;
    stats.textContent="共 "+fmt(rows.length)+" 次算子调用 · 合计有效核时 "+elapsed(layerTotal);
    const cols=4, boxW=265, boxH=68, gapX=24, gapY=22, pad=16;
    const totalRows=Math.ceil(rows.length/cols);
    const svgW=pad*2+cols*boxW+(cols-1)*gapX, svgH=pad*2+totalRows*boxH+(totalRows-1)*gapY;
    const svg=svgNode("svg",{viewBox:`0 0 ${svgW} ${svgH}`,width:svgW,height:svgH,role:"img","aria-label":"代表层执行流水线 SVG"});
    const maxUs=Math.max(1,...rows.map(timing));
    for(let i=0;i<rows.length;i++){
      const r=rows[i], col=i%cols, rowIdx=Math.floor(i/cols);
      const x=pad+col*(boxW+gapX), y=pad+rowIdx*(boxH+gapY);
      const fam=familyLabel(familyOf(r));
      const stroke=colors[fam.colorToken]??colors.neutral, fill=fills[fam.colorToken]??fills.neutral;
      if(i>0){
        const prevCol=(i-1)%cols, prevRow=Math.floor((i-1)/cols);
        const px=pad+prevCol*(boxW+gapX), py=pad+prevRow*(boxH+gapY);
        if(prevRow===rowIdx)svg.append(svgNode("line",{x1:px+boxW,y1:py+boxH/2,x2:x,y2:y+boxH/2,stroke:"#8fa8bb","stroke-width":1.5}));
        else svg.append(svgNode("path",{d:`M ${px+boxW/2} ${py+boxH} L ${px+boxW/2} ${py+boxH+10} L ${x+boxW/2} ${py+boxH+10} L ${x+boxW/2} ${y}`,fill:"none",stroke:"#8fa8bb","stroke-width":1.5,"stroke-dasharray":"4,3"}));
      }
      const g=svgNode("g",{style:"cursor:pointer",tabindex:0,role:"button","aria-label":r.id+" "+name(r)});
      g.append(svgNode("rect",{x,y,width:boxW,height:boxH,rx:7,fill,stroke,"stroke-width":1.5}));
      g.append(svgNode("rect",{x,y,width:5,height:boxH,rx:2,fill:stroke}));
      const barW=Math.max(4,Math.round((boxW-20)*timing(r)/maxUs));
      g.append(svgNode("rect",{x:x+12,y:y+boxH-9,width:boxW-20,height:4,rx:2,fill:"rgba(15,37,55,.08)"}));
      g.append(svgNode("rect",{x:x+12,y:y+boxH-9,width:barW,height:4,rx:2,fill:stroke}));
      const opTitle=(i+1)+". "+name(r);
      g.append(svgNode("text",{x:x+12,y:y+20,"font-size":12,"font-weight":700,fill:"#15283f"},opTitle.length>30?opTitle.slice(0,29)+"…":opTitle));
      const sub=(fam.familyLabel??"")+" · "+(labelOf(r)?.title??"未归属");
      g.append(svgNode("text",{x:x+12,y:y+37,"font-size":11,fill:"#526579"},sub.length>34?sub.slice(0,33)+"…":sub));
      const meta=elapsedUs(timing(r))+" ("+pct(layerTotal?100*timing(r)/layerTotal:0)+") · S"+(r.stream??"-");
      g.append(svgNode("text",{x:x+12,y:y+52,"font-size":11,"font-family":"Consolas,monospace",fill:stroke},meta));
      g.append(svgNode("title",{},r.id+" · "+name(r)+" · "+sub+" · "+elapsedUs(timing(r))));
      g.addEventListener("click",()=>jump(r.id));
      g.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();jump(r.id);}});
      svg.append(g);
    }
    const wrap=element("div",null,"timeline");
    wrap.append(svg);
    target.replaceChildren(wrap);
  }

  function physicalLayer(row){
    return row.semantic?.layerId&&row.layerComplete===true
      ?JSON.stringify([row.ppRankLabel??row.deviceId??"",row.semantic.layerId]):null;
  }

  function buildLayerTimelineSvg(title,rows){
    const timed=rows.filter(r=>r.coordinate.start!=null&&r.coordinate.duration!=null&&r.coordinate.duration>=0);
    const byStream=new Map();
    for(const r of timed){
      const k="Stream "+(r.stream??"-");
      const arr=byStream.get(k)??[];arr.push(r);byStream.set(k,arr);
    }
    const min=timed.reduce((m,r)=>Math.min(m,r.coordinate.start),Infinity);
    const max=timed.reduce((m,r)=>Math.max(m,r.coordinate.start+r.coordinate.duration),-Infinity);
    const span=Number.isFinite(min)?Math.max(1,max-min):1;
    const width=640, axis=96, end=624, laneH=24, top=28;
    const streams=[...byStream.entries()];
    const height=top+Math.max(1,streams.length)*laneH+12;
    const svg=svgNode("svg",{xmlns:svgNS,viewBox:`0 0 ${width} ${height}`,width,height,role:"img","aria-label":title});
    svg.append(svgNode("rect",{x:0,y:0,width,height,fill:"#f8fbfd"}));
    svg.append(svgNode("text",{x:10,y:17,"font-size":11.5,"font-weight":700,fill:"#122c48"},title+" · 跨度 "+elapsed(span)));
    let idx=0;
    for(const [st,list] of streams){
      const y=top+idx*laneH;
      if(idx%2===1)svg.append(svgNode("rect",{x:0,y:y-3,width,height:laneH,fill:"#eef4f8"}));
      svg.append(svgNode("text",{x:10,y:y+13,"font-size":10.5,fill:"#334155"},st));
      for(const r of list){
        const x1=axis+(r.coordinate.start-min)*(end-axis)/span;
        const w=Math.max(1.5,r.coordinate.duration*(end-axis)/span);
        const col=colors[familyLabel(familyOf(r)).colorToken]??colors.neutral;
        svg.append(svgNode("rect",{x:x1,y:y+2,width:w,height:15,rx:2,fill:col}));
      }
      idx++;
    }
    return svg;
  }

  function buildThreeColumnLayerSvg(title,rows){
    const sorted=[...rows].sort((a,b)=>(a.coordinate.start??Infinity)-(b.coordinate.start??Infinity));
    const timed=sorted.filter(r=>r.coordinate.start!=null&&r.coordinate.duration!=null);
    const min=timed.reduce((m,r)=>Math.min(m,r.coordinate.start),Infinity);
    const max=timed.reduce((m,r)=>Math.max(m,r.coordinate.start+r.coordinate.duration),-Infinity);
    const span=Number.isFinite(min)?Math.max(1,max-min):1;
    const width=1280, rowH=36, top=48, c1=360, c2=840;
    const height=top+sorted.length*rowH+16;
    const svg=svgNode("svg",{xmlns:svgNS,viewBox:`0 0 ${width} ${height}`,width,height,role:"img","aria-label":title+" 三栏逐算子明细"});
    svg.append(svgNode("rect",{x:0,y:0,width,height,fill:"#ffffff"}));
    svg.append(svgNode("rect",{x:0,y:0,width,height:top,fill:"#122c48"}));
    svg.append(svgNode("text",{x:16,y:22,"font-size":14,"font-weight":700,fill:"#ffffff"},title+" · 三栏逐算子明细 ("+sorted.length+" 条 · 有效核时 "+elapsed(tally(sorted))+")"));
    svg.append(svgNode("text",{x:16,y:40,"font-size":11,fill:"#b7d2ee"},"算子 / 语义阶段 / 有效核时"));
    svg.append(svgNode("text",{x:c1+10,y:40,"font-size":11,fill:"#b7d2ee"},"真实比例时间线（跨度 "+elapsed(span)+"）"));
    svg.append(svgNode("text",{x:c2+12,y:40,"font-size":11,fill:"#b7d2ee"},"输入输出 Shape / 流 / Bound"));
    for(let i=0;i<sorted.length;i++){
      const r=sorted[i], y=top+i*rowH;
      if(i%2===1)svg.append(svgNode("rect",{x:0,y,width,height:rowH,fill:"#f7fafd"}));
      svg.append(svgNode("line",{x1:0,x2:width,y1:y+rowH,y2:y+rowH,stroke:"#e2eaf2"}));
      const fam=familyLabel(familyOf(r));
      const col=colors[fam.colorToken]??colors.neutral;
      const opLabel=(i+1)+". "+name(r);
      svg.append(svgNode("text",{x:14,y:y+15,"font-size":11.5,"font-weight":700,fill:"#15283f"},opLabel.length>38?opLabel.slice(0,37)+"…":opLabel));
      const sub=(fam.familyLabel??"")+" · "+(labelOf(r)?.title??"")+" · "+elapsedUs(timing(r));
      svg.append(svgNode("text",{x:14,y:y+30,"font-size":10,fill:"#526579"},sub.length>46?sub.slice(0,45)+"…":sub));
      if(r.coordinate.start!=null&&r.coordinate.duration!=null){
        const bx=c1+10+(r.coordinate.start-min)*(c2-c1-24)/span;
        const bw=Math.max(2,r.coordinate.duration*(c2-c1-24)/span);
        svg.append(svgNode("rect",{x:bx,y:y+10,width:bw,height:16,rx:2.5,fill:col}));
      }
      const shapeTxt=properties(r.shape??{}).slice(0,2).map(([k,v])=>k+":"+v).join(" ");
      const rightTxt=(shapeTxt?shapeTxt+" · ":"")+"S"+(r.stream??"-")+" · "+boundFor(r);
      svg.append(svgNode("text",{x:c2+12,y:y+22,"font-size":10.5,"font-family":"Consolas,monospace",fill:"#334155"},rightTxt.length>56?rightTxt.slice(0,55)+"…":rightTxt));
    }
    return svg;
  }

  function renderGallery(){
    const box=get("gallery");
    if(!box)return;
    const byType=new Map();
    for(const r of scoped){
      const key=physicalLayer(r);
      if(!key)continue;
      const type=r.layerType||familyLabel(familyOf(r)).familyLabel||"Layer";
      if(!byType.has(type))byType.set(type,{type,layerKey:key,layerId:r.semantic.layerId,rank:r.ppRankLabel??r.deviceId??"",rows:[]});
      if(byType.get(type).layerKey===key)byType.get(type).rows.push(r);
    }
    const entries=[...byType.values()];
    if(!entries.length){
      box.replaceChildren(element("p","当前范围暂无完整物理层样本可供生成逐算子 SVG 图片。","note"));
      return;
    }
    const serializer=new XMLSerializer();
    box.replaceChildren(...entries.map(entry=>{
      const card=element("article",null,"gallery-card");
      const preview=element("div",null,"gallery-preview");
      const title=[phase,entry.rank,entry.type,entry.layerId].filter(Boolean).join(" · ");
      const tlSvg=buildLayerTimelineSvg(title,entry.rows);
      preview.append(tlSvg);
      const body=element("div",null,"gallery-body");
      body.append(element("b",entry.type+" · "+entry.rows.length+" 条语义记录"),
        element("small","代表层 "+entry.layerId+(entry.rank?" ("+entry.rank+")":"")+" · 有效核时 "+elapsed(tally(entry.rows)),"note"));
      const actions=element("div",null,"gallery-actions");
      const safeName=(phase+"-"+entry.type+"-"+entry.layerId).replace(/[^A-Za-z0-9_.-]+/g,"_");
      actions.append(
        button("下载完整三栏逐算子 SVG",()=>{
          const svg=buildThreeColumnLayerSvg(title,entry.rows);
          downloadText(safeName+"-operators.svg",serializer.serializeToString(svg),"image/svg+xml;charset=utf-8");
        }),
        button("下载时间线 SVG",()=>{
          downloadText(safeName+"-timeline.svg",serializer.serializeToString(tlSvg),"image/svg+xml;charset=utf-8");
        })
      );
      body.append(actions);
      card.append(preview,body);
      return card;
    }));
  }

  function prepareFlow(){
    const layers=new Map();
    for(const row of scoped){
      const key=physicalLayer(row);
      if(key&&!layers.has(key))layers.set(key,[row.ppRankLabel??row.deviceId,row.layerType,row.semantic.layerId].filter(Boolean).join(" · "));
    }
    settings("layer",[...layers]);
    flowGraph();
    renderGallery();
  }

  let lastHotItems=[];
  function showHotDetail(item){
    const box=get("hotDetails");
    const grid=element("div",null,"hot-detail-grid");
    const left=element("div");
    const row=item.row;
    const util=rawUtilization(row);
    left.append(element("h3",name(row)+" · 热点拆解"),table(["指标","数值"],[
      ["语义阶段",familyLabel(familyOf(row)).familyLabel+" · "+(labelOf(row)?.title??"未归属")],
      ["调用次数 / 累积核时",fmt(item.count)+" 次 · "+elapsed(item.total)],
      ["均值 / p50 / p95 / max",[item.mean,item.p50,item.p95,item.max].map(v=>elapsedUs(v)).join(" / ")],
      ["Bound 候选",boundFor(row)],
      ...(util?[["MFU / 逻辑 MBU",pct(util.mfu)+" / "+pct(util.mbu)]]:[]),
    ]));
    const gp=item.pipes??weightedGroupPipes(item.rows??[row]);
    const activeGp=Object.values(gp).filter(x=>x.value!=null);
    if(activeGp.length){
      left.append(element("h4","PMU 流水线比例（同侧有效核时加权）"),table(["流水线","加权占比","有效样本 / 侧核时"],activeGp.map(p=>[
        p.label,barTrack(p.value*100),fmt(p.n)+" / "+fmt(p.total)+" · "+fmt(p.sideUs)+" μs",
      ])));
    }
    const right=element("div");
    right.append(element("h3","代表样本与 Shape"),element("pre",getJsonTree(row.shape??{})),
      button("在时间线定位最慢样本 "+row.id,()=>jump(row.id)));
    grid.append(left,right);
    box.replaceChildren(grid);
  }

  function hotspots(){
    const search=get("hotQuery").value.toLowerCase().trim(), bound=get("bound").value, sort=get("hotSort").value;
    const hScope=get("hotScope").value, limit=Number(get("hotLimit").value)||20;
    const semRows=scoped.filter(r=>r.semantic&&(!hScope||familyOf(r)===hScope));
    const scopeTotal=tally(semRows)||1;
    const signatures=new Map();
    const byBound=new Map();
    for(const row of semRows){
      const b=boundFor(row);
      const bCur=byBound.get(b)??{bound:b,calls:0,us:0};
      bCur.calls+=row.semantic.calls;bCur.us+=timing(row);
      byBound.set(b,bCur);
      if(bound&&b!==bound)continue;
      const group=familyOf(row);
      if(search&&![name(row),labelOf(row)?.title,familyLabel(group).familyLabel,b,getJsonTree(row.shape??{})]
        .some(text=>String(text??"").toLowerCase().includes(search)))continue;
      const key=JSON.stringify([name(row),group,keyOf(row),b,row.shape??{}]);
      const slot=signatures.get(key)??{row,count:0,values:[],rows:[],total:0};
      slot.total+=timing(row);slot.count+=row.semantic.calls;slot.values.push(timing(row));slot.rows.push(row);
      if(timing(row)>timing(slot.row))slot.row=row;
      signatures.set(key,slot);
    }
    const items=[...signatures.values()].map(item=>{
      const sorted=[...item.values].sort((a,b)=>a-b);
      const pipes=weightedGroupPipes(item.rows);
      return {...item,pipes,mean:item.total/Math.max(1,item.count),p50:quantile(sorted,0.5),p95:quantile(sorted,0.95),max:sorted[sorted.length-1]??0};
    }).sort((a,b)=>b[sort]-a[sort]||name(a.row).localeCompare(name(b.row),"zh-CN"));
    lastHotItems=items;

    get("hotBasis").textContent="热点统计范围："+(hScope?familyLabel(hScope).familyLabel:"当前执行域全部阶段")+" · 有效核时 Σ = "+elapsed(scopeTotal)+" · 共 "+fmt(items.length)+" 类算子签名。点击算子名称展开详细 Shape 与样本分析。";
    const top1=items[0];
    const top5Us=items.slice(0,5).reduce((s,x)=>s+x.total,0);
    get("hotCards").replaceChildren(...[
      ["范围内有效核时",elapsed(scopeTotal)],
      ["首位热点",top1?name(top1.row)+" ("+pct(100*top1.total/scopeTotal)+")":"—"],
      ["Top 5 累计占比",pct(100*top5Us/scopeTotal)],
      ["算子签名种类",fmt(items.length)+" 类"],
    ].map(([k,v])=>{const d=element("div");d.append(element("b",v),element("span",k));return d;}));

    const result=get("hotTable");
    if(!items.length){result.replaceChildren(element("p","当前筛选下没有热点。","note"));get("hotDetails").replaceChildren();return;}
    result.replaceChildren(table(
      ["#","算子与原始形状","语义阶段与子阶段","Bound","调用","有效核时 / 占比","均值 / p50 / p95 / max (μs)","AIC MAC / AIV Vec","MTE2 AIC / AIV","MFU / MBU","定位"],
      items.slice(0,limit).map((item,idx)=>{
        const row=item.row;
        const sig=element("div");
        sig.append(button(name(row),()=>showHotDetail(item)));
        if(nonempty(row.shape))sig.append(element("small",properties(row.shape).slice(0,2).map(([k,v])=>k+": "+v).join(" · ")));
        const label=element("div",labelOf(row)?.title??"未归属");label.prepend(statusFor(row));
        const timeCell=element("div");
        timeCell.append(element("strong",elapsed(item.total)),element("div"),barTrack(100*item.total/scopeTotal,colors[familyLabel(familyOf(row)).colorToken]));
        const statsText=[item.mean,item.p50,item.p95,item.max].map(v=>fmt(v)).join(" / ");
        const macVec=fmtRatio(item.pipes?.aic_mac_ratio?.value)+" / "+fmtRatio(item.pipes?.aiv_vec_ratio?.value);
        const mte2Pair=fmtRatio(item.pipes?.aic_mte2_ratio?.value)+" / "+fmtRatio(item.pipes?.aiv_mte2_ratio?.value);
        let mfuW=0,mfuD=0,mbuW=0,mbuD=0;
        for(const r of item.rows){
          const u=rawUtilization(r),d=timing(r);
          if(u&&Number.isFinite(u.mfu)&&d>0){mfuW+=u.mfu*d;mfuD+=d;}
          if(u&&Number.isFinite(u.mbu)&&d>0){mbuW+=u.mbu*d;mbuD+=d;}
        }
        const uText=mfuD>0||mbuD>0?(mfuD>0?pct(mfuW/mfuD):"—")+" / "+(mbuD>0?pct(mbuW/mbuD):"—"):"—";
        return [String(idx+1),sig,label,boundFor(row),fmt(item.count),timeCell,statsText,macVec,mte2Pair,uText,button(row.id,()=>jump(row.id))];
      })
    ));

    // Bound distribution table
    const bList=[...byBound.values()].sort((a,b)=>b.us-a.us);
    get("hotBoundTable").replaceChildren(table(["Bound 候选","调用数","有效核时","占比"],bList.map(b=>[
      b.bound,fmt(b.calls),elapsed(b.us),barTrack(100*b.us/scopeTotal),
    ])));

    // Long-tail outlier samples (n >= 10, duration > p95 and > 1.5*p50)
    const tails=[];
    for(const item of items){
      if(item.rows.length<10||item.p50<=0)continue;
      for(const r of item.rows){
        const t=timing(r);
        if(t>item.p95&&t>item.p50*1.5)tails.push({r,t,p50:item.p50,ratio:t/item.p50});
      }
    }
    tails.sort((a,b)=>b.t-a.t);
    get("hotTails").replaceChildren(tails.length
      ?table(["样本 ID","算子","语义阶段","本次耗时","同组 p50","倍率"],tails.slice(0,15).map(x=>[
        button(x.r.id,()=>jump(x.r.id)),name(x.r),familyLabel(familyOf(x.r)).familyLabel,elapsedUs(x.t),elapsedUs(x.p50),num2.format(x.ratio)+"×",
      ]))
      :element("p","当前范围内未检出显著同形状长尾偏高样本。","note"));

    // Comm, uncovered gap, and cache summary for complete cycle
    if(get("hotSystem")){
      const commRows=semRows.filter(r=>r.semantic?.role==="comm");
      const cacheRows=semRows.filter(r=>Boolean(cacheKey(r)));
      const allUnion=unionUs(semRows);
      const spanUs=timeBound?timeBound.max-timeBound.min:null;
      const gapUs=spanUs!=null&&allUnion!=null?Math.max(0,spanUs-allUnion):null;
      get("hotSystem").replaceChildren(table(["系统维度","调用数 / 口径","耗时","占比"],[
        ["显式通信核 (role=comm)",fmt(commRows.reduce((s,r)=>s+r.semantic.calls,0))+" 次",elapsed(tally(commRows)),pct(100*tally(commRows)/scopeTotal)],
        ["带 Cache 读写标签整核",fmt(cacheRows.reduce((s,r)=>s+r.semantic.calls,0))+" 次",elapsed(tally(cacheRows)),pct(100*tally(cacheRows)/scopeTotal)],
        ["周期未覆盖空隙 (span - union)",spanUs!=null?"墙钟口径":"缺测",gapUs!=null?elapsed(gapUs):"缺测",spanUs?pct(100*(gapUs??0)/spanUs):"—"],
      ]));
    }
  }

  function refreshView(){
    get("phase").value=phase;get("aggregationMode").value=mode;get("executionScope").value=scope;get("unit").value=unit;
    selected=null;get("inspector").replaceChildren();delete get("inspector").dataset.rowId;
    get("hotDetails").replaceChildren();
    get("query").value="";get("family").value="";get("cacheFilter").value="";
    if(get("stageFilter"))get("stageFilter").value="";
    if(get("candidatesOnly"))get("candidatesOnly").checked=false;get("pan").value="0";get("zoom").value="1";
    scoped=scopedRows();
    familyCards();buildWindows();renderModuleSections();metricSummary();prepareFlow();prepareTimeline();renderInsights();
    settings("bound",[["","全部 Bound"],...[...new Set(scoped.filter(row=>row.semantic).map(boundFor))].sort().map(label=>[label,label])]);
    hotspots();captureWindowMetadata();
  }

  const notifyParent=(kind,payload)=>{
    if(window.parent!==window&&location.origin!=="null")window.parent.postMessage({kind,runId:run.id,...payload},location.origin);
  };
  get("phase").onchange=()=>{
    phase=get("phase").value;
    if(scope==="main"&&!hasMainIn(phase))scope="all";
    refreshView();notifyParent("kernelscope:report-phase",{phase});
  };
  get("aggregationMode").onchange=()=>{mode=get("aggregationMode").value;refreshView();notifyParent("kernelscope:report-view",{mode,scope});};
  get("executionScope").onchange=()=>{scope=get("executionScope").value;refreshView();notifyParent("kernelscope:report-view",{mode,scope});};
  get("unit").onchange=()=>{unit=get("unit").value;refreshView();};
  get("window").onchange=()=>{activeWindowId=get("window").value;get("zoom").value="1";get("pan").value="0";renderWindowShortcuts();prepareTimeline();};
  for(const id of ["family","stageFilter","cacheFilter","candidatesOnly","contexts"]){
    if(get(id))get(id).onchange=()=>{refreshRows();if(id==="family")familyCards();if(id==="stageFilter")renderTimeline();};
  }
  get("query").oninput=()=>refreshRows();
  get("prev").onclick=()=>{page--;renderRows();};
  get("next").onclick=()=>{page++;renderRows();};
  get("layer").onchange=flowGraph;
  get("zoom").oninput=get("pan").oninput=renderTimeline;
  get("zoomReset").onclick=()=>{get("zoom").value="1";get("pan").value="0";renderTimeline();};
  const plotEl=get("plot");
  plotEl.addEventListener("wheel",e=>{
    if(!timeBound||!e.ctrlKey&&!e.shiftKey)return;
    e.preventDefault();
    const cur=Number(get("zoom").value);
    const next=Math.max(1,Math.min(128,Number((cur*(e.deltaY<0?1.25:0.8)).toFixed(2))));
    if(next!==cur){get("zoom").value=String(next);renderTimeline();}
  },{passive:false});
  // Continuous W/S/A/D keyboard zoom & pan when plot is focused or hovered
  let plotHover=false, keyRaf=0;
  const activeKeys=new Set();
  plotEl.addEventListener("mouseenter",()=>{plotHover=true;});
  plotEl.addEventListener("mouseleave",()=>{plotHover=false;});
  function stepKeys(){
    if(!activeKeys.size||!timeBound){keyRaf=0;return;}
    const zEl=get("zoom"), pEl=get("pan");
    let z=Number(zEl.value), p=Number(pEl.value), dirty=false;
    if(activeKeys.has("w")){z=Math.min(128,Number((z*1.06).toFixed(2)));dirty=true;}
    if(activeKeys.has("s")){z=Math.max(1,Number((z/1.06).toFixed(2)));dirty=true;}
    if(activeKeys.has("a")){p=Math.max(0,Math.round(p-18/Math.sqrt(z)));dirty=true;}
    if(activeKeys.has("d")){p=Math.min(1000,Math.round(p+18/Math.sqrt(z)));dirty=true;}
    if(dirty){zEl.value=String(z);pEl.value=String(p);renderTimeline();}
    keyRaf=requestAnimationFrame(stepKeys);
  }
  window.addEventListener("keydown",e=>{
    const tag=document.activeElement?.tagName;
    if(tag==="INPUT"||tag==="TEXTAREA"||tag==="SELECT")return;
    if(!plotHover&&document.activeElement!==plotEl)return;
    const k=e.key.toLowerCase();
    if(k==="w"||k==="s"||k==="a"||k==="d"){
      e.preventDefault();
      activeKeys.add(k);
      if(!keyRaf)keyRaf=requestAnimationFrame(stepKeys);
    }
  });
  window.addEventListener("keyup",e=>{activeKeys.delete(e.key.toLowerCase());});
  window.addEventListener("blur",()=>{activeKeys.clear();});
  let dragging=false, dragX=0, dragPan=0;
  plotEl.addEventListener("mousedown",e=>{if(e.button!==0||!timeBound)return;dragging=true;dragX=e.clientX;dragPan=Number(get("pan").value);});
  window.addEventListener("mousemove",e=>{
    if(!dragging)return;
    const dx=e.clientX-dragX;
    const next=Math.max(0,Math.min(1000,Math.round(dragPan-dx*1.2)));
    if(String(next)!==get("pan").value){get("pan").value=String(next);renderTimeline();}
  });
  window.addEventListener("mouseup",()=>{dragging=false;});
  for(const id of ["hotScope","hotSort","hotLimit","bound"])get(id).onchange=hotspots;
  get("hotQuery").oninput=hotspots;
  if(get("csvExport"))get("csvExport").onclick=()=>{
    const header=["RowID","Stream","Operator","SemanticStage","Substage","StartUs","DurationUs","EffectiveUs","Bound","Shape"];
    const lines=[header.join(","),...filtered.map(r=>[
      r.id,r.stream??"",name(r),familyLabel(familyOf(r)).familyLabel,labelOf(r)?.title??"",
      r.coordinate.start??"",r.coordinate.duration??"",timing(r),boundFor(r),JSON.stringify(r.shape??{}),
    ].map(csvEscape).join(","))];
    downloadText("kernelscope-filtered-operators.csv","\uFEFF"+lines.join("\n"),"text/csv;charset=utf-8");
  };
  if(get("hotCsv"))get("hotCsv").onclick=()=>{
    const header=["Rank","Operator","SemanticStage","Substage","Bound","Calls","TotalUs","MeanUs","P50Us","P95Us","MaxUs","Shape"];
    const lines=[header.join(","),...lastHotItems.map((it,i)=>[
      i+1,name(it.row),familyLabel(familyOf(it.row)).familyLabel,labelOf(it.row)?.title??"",boundFor(it.row),
      it.count,it.total,it.mean.toFixed(3),it.p50.toFixed(3),it.p95.toFixed(3),it.max.toFixed(3),JSON.stringify(it.row.shape??{}),
    ].map(csvEscape).join(","))];
    downloadText("kernelscope-hotspots.csv","\uFEFF"+lines.join("\n"),"text/csv;charset=utf-8");
  };
  get("zoomCopy").onclick=()=>{
    const svg=get("plot").querySelector("svg");
    if(!svg)return;
    downloadText("kernelscope-timeline.svg",new XMLSerializer().serializeToString(svg),"image/svg+xml;charset=utf-8");
  };
  settings("phase",data.phases.map(id=>[id,id==="P"?"Prefill · P":"Decode · D"]));
  refreshView();
  if(window.parent!==window&&location.origin!=="null"){
    window.kernelScopeReportEditor({runId:run.id,origin:location.origin,architecture:true},()=>selected,row=>row.dataset.id);
  }
  if(focus&&byId.has(focus))jump(focus);
})();
