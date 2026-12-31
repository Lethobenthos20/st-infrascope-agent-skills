"""Frozen Qwen report presentation. Standard library only; no model defaults.

Layout JSON contains presentation coordinates, never replaces graph-ledger.json.
Explicit text is wrapped without truncation. Browser font/bounds QA is still required.
"""
import argparse
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path
from wire_geometry import audit as audit_wires

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
COLORS = {
    'shape': ('#f4f6f9', '#aebdcd', '#304257'),
    'norm': ('#eaf1ff', '#8eaff1', '#245fb5'),
    'mm': ('#eaf6ee', '#8cc7a0', '#17653a'),
    'act': ('#fff5df', '#efc26c', '#8b580b'),
    'attn': ('#f3eafd', '#bf9be1', '#6d3e96'),
    'merge': ('#fceced', '#e7a0a6', '#a53744'),
    'port': ('#eef7fa', '#78afbc', '#245967'),
    'conv': ('#e5f7f5', '#82c4b8', '#166b5e'),
    'cache': ('#edf9fa', '#168491', '#175b65'),
    'scratch': ('#f5effb', '#ad82c2', '#71428a'),
    'weight': ('#f4f5f7', '#a3aebb', '#465569'),
}
INK = {'data': '#527b9e', 'gate': '#bd8a32', 'residual': '#c45260',
       'port': '#338395', 'read': '#006b50', 'write': '#822899', 'retain': '#8594a5'}
BADGES = {'read': '#006b50', 'write': '#822899', 'scratch': '#365678', 'weight': '#535b65'}
STAGE_COLORS = ('#edf3ff','#fdeeee','#fff2e2','#edf8ed','#e7f6f5','#f3eafd','#fff8e2')


def esc(value):
    return html.escape(str(value), quote=True)


def wrap(text, size, width):
    """Conservative CJK/Latin estimate; final glyph bounds checked in browser."""
    rows, line, used = [], '', 0
    tokens = re.findall(r'[A-Za-z0-9_]+|[^\n]|\n', str(text))
    tokens = [part for token in tokens for part in (list(token) if len(token)*size*.66>width else [token])]
    for ch in tokens:
        unit = sum(size * (1 if unicodedata.east_asian_width(c) in 'WF' else .66) for c in ch)
        if ch == '\n' or (line and used + unit > width):
            rows.append(line)
            line, used = '', 0
        if ch != '\n':
            line += ch
            used += unit
    if line:
        rows.append(line)
    return rows


class Diagram:
    def __init__(self, key, number, title, width, height, subtitle):
        if not re.fullmatch(r'[A-Za-z][\w-]*', key):
            raise ValueError('Diagram id must be an HTML-safe identifier')
        self.key, self.number, self.title = key, number, title
        self.w, self.h, self.subtitle = width, height, subtitle
        self.nodes, self.edges, self.labels, self.links, self.notes, self.groups = {}, [], [], [], [], []
        self.junctions = {}

    def n(self, id, x, y, w, h, title, *lines, kind='shape', ref=None, badges=()):
        if id in self.nodes:
            raise ValueError('Duplicate node: ' + id)
        if kind not in COLORS:
            raise ValueError('Unknown node kind: ' + kind)
        self.nodes[id] = dict(id=id, x=x, y=y, w=w, h=h, title=title, lines=list(lines), kind=kind, ref=ref, badges=list(badges))
        return id

    def p(self, id, side, fraction=.5):
        if id in self.junctions:
            j=self.junctions[id];return (j['x'],j['y'])
        n = self.nodes[id]
        x, y, w, h = (n[k] for k in ('x', 'y', 'w', 'h'))
        return {'t': (x+w*fraction,y), 'b': (x+w*fraction,y+h), 'l': (x,y+h*fraction), 'r': (x+w,y+h*fraction)}[side]

    def e(self, a, b, sp='b', tp='t', via=(), kind='data', sf=.5, tf=.5, tensor=None):
        points = [self.p(a,sp,sf), *via, self.p(b,tp,tf)]
        if len(points) == 2 and points[0][0] != points[1][0] and points[0][1] != points[1][1]:
            mid = (points[0][1]+points[1][1])/2
            points = [points[0], (points[0][0],mid), (points[1][0],mid), points[1]]
        edge=dict(id=f'e{len(self.edges)+1}',source=a, target=b, kind=kind, tensor=tensor,
                  points=[p for i,p in enumerate(points) if i==0 or p!=points[i-1]])
        self.edges.append(edge)
        return edge['id']

    def fanout(self, source, targets, y, tensor, kind='data'):
        """One tensor, one stem/bus, declared junctions, independent final arrows."""
        sx,sy=self.p(source,'b');xs=sorted(set([sx]+[self.p(t,'t')[0] for t in targets]))
        prefix=f'j{len(self.junctions)}-';ids={x:prefix+str(i) for i,x in enumerate(xs)}
        for x in xs:self.junctions[ids[x]]=dict(x=x,y=y,tensor=tensor)
        self.e(source,ids[sx],tensor=tensor,kind=kind)
        ix=xs.index(sx)
        for i in range(ix,0,-1):self.e(ids[xs[i]],ids[xs[i-1]],tensor=tensor,kind=kind)
        for i in range(ix,len(xs)-1):self.e(ids[xs[i]],ids[xs[i+1]],tensor=tensor,kind=kind)
        for target in targets:self.e(ids[self.p(target,'t')[0]],target,tensor=tensor,kind=kind)

    def wire_audit(self):
        labels=[]
        def bounds(key,x,y,t,size):
            width=sum(size*(1 if unicodedata.east_asian_width(ch) in 'WF' else .66) for ch in t)
            labels.append((key,(x,y-size*1.1,width,size*1.3)))
        for i,(x,y,t,c,size) in enumerate(self.labels):
            bounds('label:'+str(i),x,y,t,size)
        bounds('title',60,55,'图 '+self.number+'｜'+self.title,32)
        bounds('subtitle',60,100,self.subtitle,22)
        bounds('reading-rule',60,143,'实线：数据依赖；红色虚线：原值残差旁路；同名〔接续标签〕：同一张量；框内多步不表示融合算子。',20)
        if any(n['badges'] for n in self.nodes.values()):
            labels.append(('cache-legend',(60,164,1500,32)))
        for i,(x,y,w,h,title) in enumerate(self.groups):bounds('group:'+str(i),x+20,y+34,title,24)
        for i,(y,lines) in enumerate(self.notes):
            for j,line in enumerate(lines):bounds(f'note:{i}:{j}',80,y+31+j*32,line,19)
        return audit_wires(self.nodes,self.edges,self.junctions,self.w,self.h,labels)

    def link(self, producer, consumer, token):
        self.links.append(dict(producer=producer, consumer=consumer, token=token))

    def label(self, x, y, text, color='#4b6078', size=20):
        self.labels.append((x,y,text,color,size))

    def note(self, y, *lines):
        self.notes.append((y,lines))

    def group(self, x, y, w, h, title):
        self.groups.append((x,y,w,h,title))

    def validate_refs(self, ledger):
        known={g['id']+':'+n['id'] for g in ledger['graphs'] for n in g['nodes']}
        missing=sorted({ref for n in self.nodes.values() if n['ref'] for ref in n['ref'].split('|') if ref not in known})
        if missing:
            raise ValueError('Unknown semantic refs: '+', '.join(missing))

    def validate(self):
        errors = []
        for id,n in self.nodes.items():
            if not (0 <= n['x'] < n['x']+n['w'] <= self.w and 180 <= n['y'] < n['y']+n['h'] <= self.h):
                errors.append(f'Node outside drawing area: {id}')
        for i,a in enumerate(list(self.nodes.values())):
            for b in list(self.nodes.values())[i+1:]:
                if max(a['x'],b['x']) < min(a['x']+a['w'],b['x']+b['w']) and max(a['y'],b['y']) < min(a['y']+a['h'],b['y']+b['h']):
                    errors.append(f'Overlapping nodes: {a["id"]}, {b["id"]}')
        for e in self.edges:
            if e['kind'] not in INK:
                errors.append('Unknown edge kind: '+e['kind'])
            for a,b in zip(e['points'], e['points'][1:]):
                if a[0] != b[0] and a[1] != b[1]:
                    errors.append(f'Diagonal edge: {e["source"]} -> {e["target"]}')
                for id,n in self.nodes.items():
                    if id in (e['source'],e['target']):
                        continue
                    x,y,w,h = (n[k] for k in ('x','y','w','h'))
                    if a[0] == b[0]:
                        hit = x<a[0]<x+w and max(min(a[1],b[1]),y)<min(max(a[1],b[1]),y+h)
                    else:
                        hit = y<a[1]<y+h and max(min(a[0],b[0]),x)<min(max(a[0],b[0]),x+w)
                    if hit:
                        errors.append(f'Edge {e["source"]}->{e["target"]} crosses node {id}')
        for link in self.links:
            for end in ('producer','consumer'):
                n = self.nodes[link[end]]
                if link['token'] not in n['title']+' '.join(n['lines']):
                    errors.append('Continuation label missing: '+str(link))
        if errors:
            raise ValueError('\n'.join(errors))

    def svg(self):
        self.validate()
        wiring=self.wire_audit()
        if wiring['issues']:
            raise ValueError('Wire audit failed: '+json.dumps(wiring['issues'],ensure_ascii=False))
        pre = self.key
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" class="layer-flow-svg" role="img" aria-labelledby="{pre}-title" style="display:block;width:100%;height:auto;min-width:1080px">', f'<title id="{pre}-title">图 {esc(self.number)}｜{esc(self.title)}</title>',f'<desc>{esc(self.subtitle)}</desc>','<defs>']
        for kind,color in INK.items():
            out.append(f'<marker id="{pre}-arrow-{kind}" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 Z" fill="{color}"/></marker>')
        out += ['</defs>',f'<rect width="{self.w}" height="{self.h}" fill="white"/>','<g font-family="Microsoft YaHei, sans-serif">']
        def txt(x,y,text,size=20,color='#304257',anchor='start',bold=False):
            out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{esc(text)}</text>')
        txt(60,55,'图 '+self.number+'｜'+self.title,32,bold=True)
        txt(60,100,self.subtitle,22)
        txt(60,143,'实线：数据依赖；红色虚线：原值残差旁路；同名〔接续标签〕：同一张量；框内多步不表示融合算子。',20,'#64748b')
        if any(n['badges'] for n in self.nodes.values()):
            for j,(mode,label) in enumerate([('read','读 CACHE → 输入历史'),('write','写 CACHE → 更新状态')]):
                out.append(f'<rect x="{60+j*350}" y="164" width="330" height="32" rx="4" fill="{BADGES[mode]}"/>')
                txt(225+j*350,187,label,21,'#fff','middle',True)
            txt(775,187,'金色粗框 = 主流程缓存读写点；下方保留详细展开',21,'#976000',bold=True)
        for x,y,w,h,title in self.groups:
            out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#fcfdff" stroke="#b8c4d3" stroke-width="1.5" stroke-dasharray="8 6"/>')
            txt(x+20,y+34,title,24,'#385d84',bold=True)
        for e in self.edges:
            d = 'M '+' L '.join(f'{x},{y}' for x,y in e['points'])
            arrow='' if e['target'] in self.junctions else f' marker-end="url(#{pre}-arrow-{e["kind"]})"'
            dash=' stroke-dasharray="12 8"' if e['kind']=='residual' else ''
            out.append(f'<path class="layer-edge" data-edge="{e["id"]}" data-tensor="{esc(e["tensor"])}" data-from="{esc(e["source"])}" data-to="{esc(e["target"])}" d="{d}" fill="none" stroke="{INK[e["kind"]]}" stroke-width="{6 if e["kind"] in ("read","write") else 3}" stroke-linejoin="round"{dash}{arrow}/>')
        for key,j in self.junctions.items():
            out.append(f'<circle class="wire-junction" data-junction="{key}" data-tensor="{esc(j["tensor"])}" cx="{j["x"]}" cy="{j["y"]}" r="5" fill="{INK["data"]}"/>')
        for n in self.nodes.values():
            x,y,w,h = (n[k] for k in ('x','y','w','h'))
            fill,stroke,color = COLORS[n['kind']]
            focus=n['badges'];header=len(focus)*42
            if focus:
                fill,stroke,color=('#fffbed','#cf8700','#503e17') if any(m in ('read','write') for m,_ in focus) else ('#f1f4f7','#677b91','#304257')
            out.append(f'<g class="layer-node" id="{pre}-{n["id"]}" data-node="{esc(n["id"])}" data-semantic-ref="{esc(n["ref"] or "")}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}" stroke-width="{4 if focus else 1.6}"/>')
            for j,(mode,label) in enumerate(focus):
                out.append(f'<rect class="cache-badge" x="{x+3}" y="{y+3+j*42}" width="{w-6}" height="42" rx="4" fill="{BADGES[mode]}"/>')
                txt(x+w/2,y+3+j*42+21+(22 if w>=500 else 19)*.34,label,22 if w>=500 else 19,'#fff','middle',True)
            for size in (21,20,19,18,17,16):
                rows=[(s,size,True) for s in wrap(n['title'],size,w-32)]
                for line in n['lines']:
                    rows += [(s,size-1,False) for s in wrap(line,size-1,w-32)]
                gap=size+9
                if len(rows)*gap <= h-header-18:
                    break
            else:
                raise ValueError('Text too tall; enlarge node instead of truncating: '+n['id'])
            baseline=y+header+(h-header-len(rows)*gap)/2+size+2
            for i,(line,s,bold) in enumerate(rows):
                txt(x+w/2,baseline+i*gap,line,s,color,'middle',bold)
            out.append('</g>')
        for i,(x,y,text,color,size) in enumerate(self.labels):
            out.append(f'<g class="wire-label" data-label="{i}">');txt(x,y,text,size,color);out.append('</g>')
        for y,lines in self.notes:
            out.append(f'<rect x="60" y="{y}" width="{self.w-120}" height="{len(lines)*32+26}" rx="8" fill="#f3f6fa"/>')
            for i,line in enumerate(lines):
                txt(80,y+31+i*32,line,19,'#536478')
        for link in self.links:
            out.append(f'<metadata class="continuation-link" data-producer="{esc(link["producer"])}" data-consumer="{esc(link["consumer"])}" data-token="{esc(link["token"])}"/>')
        return ''.join(out+['</g>','</svg>'])

    def card(self):
        return f'<div class="card qdfg-card" id="{self.key}">'+self.svg()+'</div>'

    def to_dict(self):
        return dict(key=self.key,number=self.number,title=self.title,width=self.w,height=self.h,subtitle=self.subtitle,nodes=list(self.nodes.values()),edges=self.edges,junctions=self.junctions,labels=self.labels,links=self.links,notes=self.notes,groups=self.groups)

    @classmethod
    def from_dict(cls, data):
        d=cls(*(data[k] for k in ('key','number','title','width','height','subtitle')))
        for n in data['nodes']:
            d.n(n['id'],*(n[k] for k in ('x','y','w','h','title')),*n['lines'],kind=n['kind'],ref=n.get('ref'),badges=n.get('badges',()))
        for key in ('edges','labels','links','notes','groups'):
            setattr(d,key,data.get(key,[]))
        d.junctions=data.get('junctions',{})
        return d


def table(headers, rows, operators=False):
    if operators and len(headers)!=5:
        raise ValueError('Operator table requires five columns: ID / operation / input / output / explanation')
    cls=' class="operator-detail"' if operators else ''
    body=[]
    for row in rows:
        if isinstance(row,dict):
            if not operators or row.get('color','#edf3ff') not in STAGE_COLORS:
                raise ValueError('Stage bands require the fixed Qwen operator-table palette')
            body.append('<tr class="stage"><td colspan="5" style="background:'+row.get('color','#edf3ff')+'">'+esc(row['stage'])+'</td></tr>')
        else:body.append('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>')
    return '<div class="card table-wrap"><table'+cls+'><thead><tr>'+''.join('<th>'+str(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'


def render_report(data):
    css=(ASSETS/'qwen-report.css').read_text(encoding='utf-8')
    manifest=json.loads((ASSETS/'qwen-style-lock.json').read_text(encoding='utf-8'))
    if hashlib.sha256(css.encode()).hexdigest()!=manifest['css_sha256']:
        raise ValueError('Frozen Qwen stylesheet changed; explicit user approval required for redesign')
    if len(data['metrics'])!=4:
        raise ValueError('Qwen cover has four metric cards, each with a label and scope')
    ids=[c['id'] for c in data['chapters']]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate chapter ids')
    fields=dict(TITLE=esc(data['title']),SUBTITLE=esc(data['subtitle']),LEAD=data['lead_html'],SOURCES=data['source_html'],EVIDENCE=data['evidence_html'],FOOTER=data['footer_html'],CSS=css)
    fields['METRICS']=''.join('<div class="metric">'+''.join(f'<div class="{k}">{esc(m[k])}</div>' for k in ('value','label','sub'))+'</div>' for m in data['metrics'])
    fields['TOC']=''.join(f'<li><a href="#{esc(c["id"])}">{esc(c["title"])}</a></li>' for c in data['chapters'])
    fields['CHAPTERS']=''.join(f'<h2 id="{esc(c["id"])}">{esc(c["title"])}</h2>'+c['html'] for c in data['chapters'])
    for key,value in fields.items():
        if key=='CSS':continue
        without_svg=re.sub(r'<svg\b.*?</svg>','',value,flags=re.S)
        # Exact stage bands used in the reference. No general inline-style escape hatch.
        for color in STAGE_COLORS:
            without_svg=without_svg.replace('<tr class="stage"><td colspan="5" style="background:'+color+'">','<tr class="stage"><td colspan="5">')
        if re.search(r'<style\b|\bstyle\s*=|<script\b|<link\b',without_svg,flags=re.I):
            raise ValueError('Report content must use the frozen CSS classes: '+key)
    template=(ASSETS/'report-template.html').read_text(encoding='utf-8')
    return re.sub(r'\{\{([A-Z]+)\}\}',lambda m:fields[m[1]],template)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--kind',choices=('flow','report'),required=True)
    p.add_argument('--ledger',type=Path,help='Typed semantic ledger; required for flow layouts containing ref mappings')
    p.add_argument('--force',action='store_true')
    a=p.parse_args()
    if a.output.exists() and not a.force:
        p.error('Output exists; back it up, then pass --force explicitly')
    data=json.loads(a.input.read_text(encoding='utf-8'))
    if a.kind=='flow':
        diagram=Diagram.from_dict(data)
        if any(n['ref'] for n in diagram.nodes.values()) and not a.ledger:
            p.error('Flow contains semantic refs; provide --ledger graph-ledger.json')
        if a.ledger:
            diagram.validate_refs(json.loads(a.ledger.read_text(encoding='utf-8')))
        result=diagram.svg()
    else:
        result=render_report(data)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(result,encoding='utf-8')
    print(a.output)


if __name__=='__main__':
    main()
