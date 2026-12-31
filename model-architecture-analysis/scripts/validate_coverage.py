"""Check whole-model delivery against the inventory and actual HTML contents.

This checks declared coverage, not source completeness or visual correctness.
Repeated identical layers share a graph; independent stacks keep separate indices.
"""
import argparse
import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path


class ReportRefs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.svg_depth = 0
        self.nodes, self.rows = set(), set()
        self.groups, self.row = [], None
        self.table_depth = 0
        self.nonrendered_depth = 0
        self.text_depth = 0
        self.nonrendered_tags = {'defs', 'symbol', 'metadata', 'title', 'desc', 'clippath', 'mask', 'pattern', 'script', 'style'}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.nonrendered_tags: self.nonrendered_depth += 1
        if tag == 'text': self.text_depth += 1
        if tag == 'svg': self.svg_depth += 1
        if tag == 'table': self.table_depth += 1
        if tag == 'g' and self.svg_depth:
            self.groups.append({'refs': attrs.get('data-semantic-ref', '').split('|') if not self.nonrendered_depth else [], 'text': ''})
        if tag == 'tr' and self.table_depth: self.row = {'refs': set(), 'text': ''}
        if self.row is not None:
            self.row['refs'].update(filter(None, attrs.get('data-operator-ref', '').split('|')))

    def handle_data(self, text):
        if self.text_depth and not self.nonrendered_depth:
            for g in self.groups: g['text'] += text
        if self.row is not None: self.row['text'] += text

    def handle_endtag(self, tag):
        if tag == 'g' and self.svg_depth and self.groups:
            g = self.groups.pop()
            if g['text'].strip(): self.nodes.update(filter(None, g['refs']))
        if tag == 'tr' and self.row is not None:
            if self.row['text'].strip(): self.rows.update(self.row['refs'])
            self.row = None
        if tag == 'svg': self.svg_depth -= 1
        if tag == 'table': self.table_depth -= 1
        if tag == 'text': self.text_depth -= 1
        if tag in self.nonrendered_tags: self.nonrendered_depth -= 1


def validate(plan, ledger, report):
    errors, unknowns, roots, stack_results = [], [], set(), []
    graphs = {g['id']: g for g in ledger.get('graphs', [])}
    sources = {s['id'] for s in ledger.get('sources', [])}
    scope = plan.get('delivery_scope')
    if plan.get('schema_version') != 1: errors.append('coverage plan requires schema_version=1')
    if scope not in ('full_model', 'partial'): errors.append('delivery_scope must be full_model or partial')
    if scope == 'partial' and not plan.get('scope_reason'): errors.append('partial delivery requires scope_reason')
    stacks, components = plan.get('stacks', []), plan.get('components', [])
    if not stacks and not components: errors.append('model inventory is empty')
    def evidence(item, label):
        refs = item.get('evidence', [])
        if not refs or any(x not in sources for x in refs): errors.append(label + ' requires known evidence IDs')
    def graph_ref(gid, label):
        if gid not in graphs: errors.append(label + ' unknown graph ' + str(gid))
        else: roots.add(gid)
    ids = [s.get('id') for s in stacks] + [c.get('id') for c in components]
    if None in ids or len(ids) != len(set(ids)): errors.append('inventory IDs must be present and unique')
    ledger_stacks = sum(bool(s.get('from_ledger_variants')) for s in stacks)
    if ledger.get('expected_layer_count') is not None and ledger_stacks != 1:
        errors.append('include the ledger variant inventory exactly once; do not shrink it to the sample')
    for stack in stacks:
        sid = str(stack.get('id'))
        if stack.get('from_ledger_variants'):
            count, variants = ledger.get('expected_layer_count'), ledger.get('variants', [])
        else:
            evidence(stack, 'stack ' + sid)
            count, variants = stack.get('count'), stack.get('variants', [])
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            errors.append('stack ' + sid + ' requires a positive source-backed count'); continue
        assigned = []
        if not variants: errors.append('stack ' + sid + ' requires execution variants')
        for variant in variants:
            evidence(variant, 'variant ' + str(variant.get('id')))
            graph_ref(variant.get('graph'), 'variant ' + str(variant.get('id')))
            positions = variant.get('layer_indices')
            if not isinstance(positions, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in positions):
                errors.append('variant requires zero-based layer_indices'); continue
            assigned.extend(positions)
        duplicates = sorted(x for x, n in Counter(assigned).items() if n > 1)
        missing = sorted(set(range(count)) - set(assigned))
        extra = sorted(set(assigned) - set(range(count)))
        if duplicates or missing or extra: errors.append('stack ' + sid + ' layer assignment is incomplete or overlaps')
        stack_results.append(dict(id=sid,expected=count,assigned=len(assigned),missing=missing,extra=extra,duplicates=duplicates))
    for component in components:
        label = 'component ' + str(component.get('id'))
        evidence(component, label)
        presence = component.get('presence')
        if presence == 'present': graph_ref(component.get('graph'), label)
        elif presence in ('absent', 'unknown'):
            if not component.get('reason'): errors.append(label + ' needs an absence/unknown explanation')
            if presence == 'unknown': unknowns.append(label + ': ' + component.get('reason', 'unknown'))
        else: errors.append(label + ' requires presence=present|absent|unknown')
    # Follow composite and scan bodies: a wrapper box is not its implementation.
    required, visiting = set(), set()
    def expand(gid):
        if gid in visiting: errors.append('recursive graph dependency ' + gid); return
        if gid in required: return
        if gid not in graphs: errors.append('missing expanded graph ' + str(gid)); return
        visiting.add(gid); required.add(gid)
        for node in graphs[gid]['nodes']:
            if node.get('kind') == 'composite':
                child = node.get('subgraph')
                if not child: errors.append(gid + ': composite has no subgraph')
                else: expand(child)
            body = node.get('iteration', {}).get('body_graph')
            if body: expand(body)
        visiting.remove(gid)
    for root in sorted(roots): expand(root)
    parsed = ReportRefs(); parsed.feed(report)
    known = {g['id'] + ':' + n['id'] for g in graphs.values() for n in g['nodes']}
    for ref in sorted((parsed.nodes | parsed.rows) - known): errors.append('HTML references unknown semantic node ' + ref)
    details = []
    for gid in sorted(required):
        expected = {gid + ':' + n['id'] for n in graphs[gid]['nodes']}
        details.append(dict(graph=gid,nodes=len(expected),missing_diagram_nodes=sorted(expected-parsed.nodes),missing_operator_rows=sorted(expected-parsed.rows)))
    complete = [r['graph'] for r in details if not r['missing_diagram_nodes'] and not r['missing_operator_rows']]
    missing = [r['graph'] for r in details if r['graph'] not in complete]
    if errors: status = 'fail'
    elif scope == 'partial': status = 'partial'
    elif missing: status = 'fail'
    elif unknowns: status = 'partial'
    else: status = 'pass'
    return dict(status=status,delivery_scope=scope,errors=errors,unknowns=unknowns,stacks=stack_results,required_graphs=sorted(required),complete_graphs=complete,incomplete_graphs=missing,graphs=details,
                not_checked=['completeness of inventory against config/weights/source','formula semantics','shape compatibility','visibility/visual rendering','parameter and memory accounting'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--ledger',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    if a.output.resolve() in {a.plan.resolve(),a.ledger.resolve(),a.report.resolve()}:p.error('output cannot replace an input')
    result=validate(json.loads(a.plan.read_text(encoding='utf-8-sig')),json.loads(a.ledger.read_text(encoding='utf-8-sig')),a.report.read_text(encoding='utf-8'))
    with a.output.open('w' if a.overwrite else 'x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:result[k] for k in ('status','required_graphs','complete_graphs','incomplete_graphs','errors')},ensure_ascii=False))
    return int(result['status']=='fail')

if __name__=='__main__':raise SystemExit(main())
