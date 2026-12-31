"""Export CSV and HTML operator tables from the same semantic graph ledger."""
import argparse
import csv
import html
import json
from pathlib import Path
from validate_report import validate
from render_qwen_style import table

FIELDS = ["graph", "id", "kind", "op", "formula", "inputs", "outputs", "weights", "state_access", "evidence"]

def anchor(graph, node):
    return "op-" + graph.encode("utf-8").hex() + "-" + node.encode("utf-8").hex()

def rows(data):
    for graph in data["graphs"]:
        for node in graph["nodes"]:
            row = {key: node.get(key, "") for key in FIELDS}
            row["graph"] = graph["id"]
            yield {key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value) for key, value in row.items()}

def port_html(ports):
    lines=[]
    for name,p in ports.items():
        shape=','.join(map(str,p['shape']))
        prefix=html.escape(name)+': ' if len(ports)>1 else ''
        line='<span title="'+html.escape(name,quote=True)+'">'+prefix+'['+html.escape(shape)+'] '+html.escape(p.get('dtype') or 'dtype待核验')+'</span>'
        layout=p.get('layout') or ''
        # Axis order is already expressed by shape; retain only additional layout facts.
        if layout and layout not in ('×'.join(map(str,p['shape'])),shape,'['+shape+']'):
            line+='<br><span class="muted small">布局：'+html.escape(layout)+'</span>'
        lines.append(line)
    return '<br>'.join(lines) or '—'


def readable(value):
    """Human-readable metadata; preserve nested values without exposing JSON syntax."""
    if isinstance(value,dict):
        return '；'.join(html.escape(str(k))+'：'+readable(v) for k,v in value.items())
    if isinstance(value,list):return '；'.join(readable(v) for v in value)
    return html.escape(str(value))


def ordered_nodes(graph):
    """Stable dependency order, so late-added norms cannot appear after their consumers."""
    nodes=graph['nodes'];known={n['id'] for n in nodes};done=set();result=[]
    parents={node:set() for node in known}
    for edge in graph.get('edges',[]):
        src=edge['from'].split(':',1)[0];dst=edge['to'].split(':',1)[0]
        if src in known and dst in known:parents[dst].add(src)
    pending=list(nodes)
    while pending:
        ready=next((n for n in pending if parents[n['id']]<=done),None)
        if ready is None:raise ValueError('Cannot order cyclic semantic graph: '+graph['id'])
        pending.remove(ready);result.append(ready);done.add(ready['id'])
    return result

def stage_nodes(graph, stages):
    """Explicit presentation stages must preserve every node and dependency."""
    if not stages:return [(dict(label=graph.get('title',graph['id']),color='#edf3ff'),ordered_nodes(graph))]
    ids=[i for stage in stages for i in stage['nodes']]
    known={n['id']:n for n in graph['nodes']}
    if len(ids)!=len(set(ids)) or set(ids)!=set(known):raise ValueError('Stages must cover each node exactly once: '+graph['id'])
    rank={i:j for j,i in enumerate(ids)}
    for e in graph.get('edges',[]):
        a=e['from'].split(':',1)[0];b=e['to'].split(':',1)[0]
        if a in rank and b in rank and rank[a]>=rank[b]:raise ValueError('Stage order violates dependency: '+a+' -> '+b)
    return [(stage,[known[i] for i in stage['nodes']]) for stage in stages]


def html_tables(data, figure_links=None, source_links=None, stages=None, combine=False):
    """Five-column Qwen presentation; CSV retains all machine-readable fields."""
    parts=[];combined=[];combined_sources=[];step=0
    def citation(source):
        label='['+html.escape(source)+']';href=(source_links or {}).get(source)
        return '<a href="'+html.escape(href,quote=True)+'">'+label+'</a>' if href else label
    for graph in data['graphs']:
        display=[]
        if not combine:step=0
        evidence=[set(n.get('evidence',[])) for n in graph['nodes']]
        common=set.intersection(*evidence) if evidence else set()
        for stage,nodes in stage_nodes(graph,(stages or {}).get(graph['id'])):
          display.append(dict(stage=stage['label'],color=stage.get('color','#edf3ff')))
          for node in nodes:
            step+=1
            details=html.escape(node.get('formula') or '')
            for label,key in [('权重','weights'),('状态','state_access')]:
                if node.get(key):
                    details+='<br><span class="small muted">'+label+'：'+readable(node[key])+'</span>'
            specific=[s for s in node.get('evidence',[]) if s not in common]
            if specific:details+=' <span class="small">'+' '.join(citation(s) for s in specific)+'</span>'
            if node.get('subgraph'):
                details+='<br><span class="small muted">子图：'+html.escape(node['subgraph'])+'</span>'
            semantic_ref=graph['id']+':'+node['id']
            refs=(figure_links or {}).get(semantic_ref,[])
            operation=html.escape(node['op'])
            if refs:
                operation+=' <span class="small">（'+' · '.join('<a href="'+html.escape(r['href'],quote=True)+'">'+html.escape(r['label'])+'</a>' for r in refs)+'）</span>'
            display.append(['<span id="'+anchor(graph['id'],node['id'])+'" data-operator-ref="'+html.escape(semantic_ref,quote=True)+'" title="'+html.escape(semantic_ref,quote=True)+'">'+str(step)+'</span>',
                            operation,port_html(node['inputs']),port_html(node['outputs']),details])
        source_note=html.escape(graph.get('title',graph['id']))+'：'+' '.join(citation(s) for s in sorted(common)) if common else ''
        if combine:
            combined.extend(display)
            if source_note:combined_sources.append(source_note)
        else:
            parts.append(table(['#','算子名称','输入 Shape','输出 Shape','功能描述'],display,operators=True))
            if source_note:parts.append('<div class="src">共同依据 · '+source_note+'。各行特有来源另列。</div>')
    if combine:
        parts.append(table(['#','算子名称','输入 Shape','输出 Shape','功能描述'],combined,operators=True))
        if combined_sources:parts.append('<div class="src">共同依据 · '+'；'.join(combined_sources)+'。各行特有来源另列。</div>')
    return '\n'.join(parts)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True); p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--html", type=Path, required=True); p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if len({x.resolve() for x in [args.input, args.csv, args.html]}) != 3: p.error("input and output paths must differ")
    if not args.overwrite and any(x.exists() for x in [args.csv, args.html]): p.error("output exists; back up first")
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    checked = validate(data)
    if checked["status"] == "fail": p.error("fix semantic graph errors first: " + "; ".join(checked["errors"][:5]))
    records = list(rows(data))
    with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS); writer.writeheader(); writer.writerows(records)
    args.html.write_text(html_tables(data), encoding="utf-8")
    print(json.dumps({"nodes_exported": len(records), "graph_status": checked["status"], "scope": "same-source table export; visual review still required"}))

if __name__ == "__main__": main()
