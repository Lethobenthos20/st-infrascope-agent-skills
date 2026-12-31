window.kernelScopeReportEditor = function (context, selectedRow, reportRowId) {
  if (window.parent === window) return;
  const inspector = document.getElementById("inspector");
  if (!inspector) return;
  const actions = ["未标记", "可消除", "可融合", "可优化", "可多流优化"];
  const bounds = ["未标记", "MAC", "Scalar", "MTE1", "MTE2", "MTE3", "Fixpipe", "Vector", "Wait", "通信"];
  const defaultPct = [0, 100, 30, 15, 15];
  const format = n => n.toLocaleString("zh-CN", { maximumFractionDigits: 3 }) + " μs";
  let seq = 0;
  let current;
  let editor;
  let expanded = false;
  let openedOnce = false;
  let marks={};
  const rows=document.getElementById("rows");
  const plot=document.getElementById("plot");
  const scrollElement=()=>document.scrollingElement;
  const rowIdOf=row=>typeof row==="number"?context.phase+":"+row:row;

  function paintMarks(){
    for(const row of rows?.rows??[]){
      const id=rowIdOf(reportRowId(row));
      const mark=marks[id];
      let badge=row.querySelector(".ks-mark");
      if(!mark){badge?.remove();continue;}
      if(!badge){
        badge=document.createElement("span");
        badge.className="ks-mark";
        row.cells[1]?.append(badge);
      }
      const label=mark.group?mark.action+" · "+mark.group:mark.action;
      if(badge.textContent!==label)badge.textContent=label;
      if(badge.dataset.action!==mark.action)badge.dataset.action=mark.action;
    }
  }

  let pendingScroll=false;
  function publishScroll(){
    if(pendingScroll)return;
    pendingScroll=true;
    requestAnimationFrame(()=>{
      pendingScroll=false;
      send("kernelscope:report-scroll",{position:{
        top:scrollElement()?.scrollTop??0,
        plotLeft:plot?.scrollLeft??0,
        rowsTop:rows?.closest(".table-scroll")?.scrollTop??0,
      }});
    });
  }
  document.addEventListener("scroll",publishScroll,{capture:true,passive:true});
  if(rows)new MutationObserver(paintMarks).observe(rows,{childList:true});

  function send(kind, extra) {
    window.parent.postMessage({ kind, runId: context.runId, ...extra }, context.origin);
  }
  // Visitor mode: the workbench tells the report it is read-only, then file links open the
  // workbench dialog instead of navigating to the gateway's 403 page.
  let visitor = false;
  function isFileLink(anchor) {
    const href = anchor.getAttribute("href") || "";
    if (!href || href.startsWith("#")) return false;
    if (/(?:^|[?&])download=(?!0|false)/i.test(href)) return true;
    return /\.(?:zip|csv|txt)(?:$|[?#])/i.test(href);
  }
  document.addEventListener("click", event => {
    if (!visitor) return;
    const anchor = event.target?.closest?.("a[href]");
    if (!anchor || !isFileLink(anchor)) return;
    event.preventDefault();
    event.stopPropagation();
    send("kernelscope:download-attempt");
  }, true);
  let openMenuClose = null;
  document.addEventListener("pointerdown", e => {
    if (openMenuClose && !e.target.closest?.(".ks-fast-wrap")) openMenuClose();
  }, true);
  function select(label, values) {
    const wrap = document.createElement("label");
    wrap.className = "ks-fast-wrap";
    wrap.textContent = label + " ";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ks-fast-btn";
    const textSpan = document.createElement("span");
    textSpan.textContent = values[0] || "";
    const arrow = document.createElement("small");
    arrow.textContent = "▾";
    btn.append(textSpan, arrow);
    const list = document.createElement("div");
    list.className = "ks-fast-list";
    list.hidden = true;
    let curVal = values[0] || "";
    const api = {
      get value() { return curVal; },
      set value(v) {
        if (!values.includes(v)) return;
        curVal = v;
        textSpan.textContent = v;
        for (const child of list.children) {
          child.dataset.selected = child.dataset.val === v ? "true" : "false";
        }
      },
      get selectedIndex() { return Math.max(0, values.indexOf(curVal)); },
      onchange: null,
    };
    values.forEach(v => {
      const opt = document.createElement("button");
      opt.type = "button";
      opt.dataset.val = v;
      opt.textContent = v;
      opt.onclick = ev => {
        ev.stopPropagation();
        const changed = curVal !== v;
        api.value = v;
        list.hidden = true;
        openMenuClose = null;
        if (changed && typeof api.onchange === "function") api.onchange();
      };
      list.append(opt);
    });
    btn.onclick = ev => {
      ev.stopPropagation();
      if (!list.hidden) {
        list.hidden = true;
        openMenuClose = null;
        return;
      }
      if (openMenuClose) openMenuClose();
      api.value = curVal;
      list.hidden = false;
      openMenuClose = () => { list.hidden = true; openMenuClose = null; };
    };
    wrap.append(btn, list);
    return [wrap, api];
  }

  function updateSelection() {
    const row = selectedRow();
    if (row === null || row === undefined) {
      editor?.remove();
      current = undefined;
      return;
    }
    const rowId = rowIdOf(row);
    if (current === rowId && editor?.isConnected) return;
    if(context.architecture){
      inspector.querySelector("[data-architecture-stage]")?.remove();
      const step=context.architectureMap?.[rowId.split(":").at(-1)];
      if(step){
        const breadcrumb=document.createElement("p");
        breadcrumb.dataset.architectureStage=step.stage;
        const titles=String(step.stage).split(/[+/]/).map(id=>context.architectureStages?.[id.trim()]?.[1]??"未归属");
        breadcrumb.textContent="架构阶段 · "+[...new Set(titles)].join(" / ")+" · "+step.layer;
        inspector.append(breadcrumb);
      }
    }
    current = rowId;
    editor?.remove();
    editor = document.createElement("section");
    editor.className = "ks-report-editor";
    editor.setAttribute("aria-label","浮动优化标注");
    editor.textContent = "正在读取当前算子的优化标注…";
    document.body.append(editor);
    send("kernelscope:annotation", { seq: ++seq, rowId });
  }

  function render(entry) {
    const heading = document.createElement("strong");
    heading.textContent = "优化标注 · " + entry.operator;
    const result = document.createElement("p");
    result.textContent = "当前 " + format(entry.cost) + " · 预计节省 " + format(entry.saved) + " · 优化后 " + format(entry.cost - entry.saved);
    const message = document.createElement("p");
    message.setAttribute("role", "status");
    message.textContent = entry.error || "";
    const locate = document.createElement("button");
    locate.type = "button";
    locate.textContent = entry.group ? "查看关联组与收益" : "在评估表中查看";
    locate.onclick = () => send("kernelscope:open-annotation", {rowId:current});
    const architecture = document.createElement("button");
    architecture.type = "button";
    architecture.textContent = "查看架构阶段";
    architecture.onclick = () => send("kernelscope:open-architecture", {rowId:current});
    const toolbar = document.createElement("div");
    const toggled = document.createElement("details");
    if(!openedOnce){expanded=true;openedOnce=true;}
    toggled.open = expanded;
    toggled.ontoggle = () => {if(toggled.isConnected) expanded=toggled.open;};
    const summary = document.createElement("summary");
    summary.append(heading);
    toggled.append(summary, result);
    if (entry.group) {
      const group = document.createElement("p");
      group.textContent = "关联组 " + entry.group.name + " · " + entry.group.action + "。本条收益按原耗时占比分摊。";
      toggled.append(group, locate);
      if(context.architecture)toggled.append(architecture);
    } else {
      const [actionLabel, action] = select("优化类型", actions);
      const [boundLabel, bound] = select("Bound", bounds);
      action.value = entry.annotation.action || actions[0];
      bound.value = entry.annotation.bound || bounds[0];
      const percentLabel = document.createElement("label");
      percentLabel.textContent = "预计节省 (%) ";
      const percent = Object.assign(document.createElement("input"), {type:"number",min:"0",max:"100",step:"any",required:true});
      percent.value = String(entry.annotation.savingPct ?? defaultPct[action.selectedIndex]);
      if (entry.annotation.savingUs != null && entry.cost > 0) percent.value = String(Number((100*entry.saved/entry.cost).toFixed(4)));
      const originalPct = Number(percent.value);
      const originalAction = action.value;
      action.onchange = () => { percent.value=String(defaultPct[action.selectedIndex]); };
      percentLabel.append(percent);
      const note = Object.assign(document.createElement("textarea"), {maxLength:1000,rows:2,value:entry.annotation.note||"",placeholder:"优化依据或备注"});
      note.setAttribute("aria-label","优化备注");
      const form = document.createElement("div");
      form.className="ks-editor-fields";
      const save = Object.assign(document.createElement("button"), {type:"button",textContent:"保存标注"});
      toolbar.append(actionLabel,boundLabel,percentLabel,save,locate);
      if(context.architecture)toolbar.append(architecture);
      form.append(toolbar,note);
      save.onclick = () => {
        if (!percent.reportValidity()) return;
        message.textContent="正在保存…";
        save.disabled=true;
        send("kernelscope:annotation", {
          seq:++seq, rowId:current,
          patch:{
            action:action.value,bound:bound.value,savingPct:Number(percent.value),
            savingUs:action.value===originalAction && Number(percent.value)===originalPct ? entry.annotation.savingUs??null : null,
            note:note.value,
          }
        });
      };
      toggled.append(form);
    }
    toggled.append(message);
    editor.replaceChildren(toggled);
  }

  window.addEventListener("message", event => {
    if(event.source!==window.parent || event.origin!==context.origin) return;
    const entry=event.data;
    if(entry?.kind==="kernelscope:viewer-mode"){
      visitor=Boolean(entry.viewer);
      return;
    }
    if(entry?.kind==="kernelscope:marks"){
      marks=entry.marks||{};
      paintMarks();
      if(current && editor){
        const mark=marks[current];
        const shown=editor.dataset.markKey;
        const key=JSON.stringify(mark??null);
        if(shown!==undefined && key!==shown)send("kernelscope:annotation",{seq:++seq,rowId:current});
      }
      return;
    }
    if(entry?.kind==="kernelscope:restore-report-scroll"){
      const position=entry.position;
      if(!position)return;
      window.scrollTo({top:position.top,behavior:"instant"});
      if(plot)plot.scrollLeft=position.plotLeft;
      const table=rows?.closest(".table-scroll");
      if(table)table.scrollTop=position.rowsTop;
      return;
    }
    if(entry?.kind!=="kernelscope:annotation-state" || entry.rowId!==current || entry.seq!==seq || !editor?.isConnected) return;
    const action=entry.group?.action??entry.annotation.action;
    editor.dataset.markKey=JSON.stringify(action && action!=="未标记"?
      entry.group?{action,group:entry.group.name,optimizedUs:entry.group.optimizedUs}:{action}:null);
    render(entry);
    if(entry.updated && !entry.error) editor.querySelector("[role=status]").textContent="已保存，评估表已同步。";
  });
  const styles = document.querySelector("style[nonce]");
  const css = document.createElement("style");
  if (styles?.nonce) css.nonce = styles.nonce;
  css.textContent = `
    .ks-report-editor{position:fixed;z-index:40;right:16px;bottom:14px;
      width:min(350px,calc(100vw - 32px));max-height:calc(100dvh - 28px);overflow:auto;
      margin:0;padding:10px 14px;background:#fffdf8;border:1px solid #d9bb95;border-radius:12px;
      box-shadow:0 7px 28px #22354b38;color:#23364b;font:13px/1.45 system-ui,sans-serif}
    .ks-report-editor:has(details:not([open])){width:auto;max-width:calc(100vw - 32px);background:#fff0db}
    .ks-report-editor details{margin:0;padding:0;background:none;border:0}
    .ks-report-editor summary{cursor:pointer;overflow-wrap:anywhere}
    .ks-mark{display:block;width:fit-content;white-space:normal;margin:3px 0 0;
      padding:2px 6px;border-radius:5px;background:#e7f0fa;color:#26517c;font-weight:650}
    .ks-mark[data-action="可消除"]{background:#e9e9e9;color:#505050}
    .ks-mark[data-action="可优化"]{background:#ffe9d2;color:#80430e}
    .ks-mark[data-action="可多流优化"]{background:#f2e4f8;color:#6b2586}
    .ks-report-editor p{margin:6px 0}
    .ks-editor-fields>div{display:flex;align-items:center;flex-wrap:wrap;gap:7px}
    .ks-fast-wrap{position:relative;display:inline-flex;align-items:center;gap:4px}
    .ks-fast-btn{display:inline-flex;align-items:center;gap:5px;padding:3px 8px;border:1px solid #cdb89d;border-radius:6px;background:#fff;color:#23364b;font:inherit;font-weight:600;cursor:pointer}
    .ks-fast-btn small{color:#6a7b8c;font-size:11px}
    .ks-fast-list{position:absolute;left:0;bottom:calc(100% + 4px);z-index:80;min-width:112px;max-height:220px;overflow-y:auto;padding:4px;background:#fff;border:1px solid #cbd8e3;border-radius:8px;box-shadow:0 8px 24px #16293d2b;display:flex;flex-direction:column;gap:1px}
    .ks-fast-list[hidden]{display:none!important}
    .ks-fast-list>button{border:0;border-radius:5px;background:transparent;color:#23394d;padding:5px 8px;text-align:left;font:inherit;cursor:pointer;white-space:nowrap}
    .ks-fast-list>button:hover{background:#edf4fb;color:#134a78}
    .ks-fast-list>button[data-selected="true"]{background:#e6f2fc;color:#0f4c81;font-weight:700}
    .ks-report-editor input[type=number]{width:76px}
    .ks-report-editor textarea{width:100%;margin-top:8px;padding:6px;box-sizing:border-box}
  `;
  document.head.append(css);
  new MutationObserver(updateSelection).observe(inspector, {childList:true});
  updateSelection();
};

