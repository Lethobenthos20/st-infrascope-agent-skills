"""Delivery regressions: a single correct layer must not stand for a whole model."""
import copy
import unittest
from test_report_contract import sample
from validate_coverage import validate


def fixture():
    ledger=sample();ledger['expected_layer_count']=2
    other=copy.deepcopy(ledger['graphs'][0]);other['id']='alternate'
    ledger['graphs'].append(other)
    ledger['variants']=[dict(id='regular',layer_indices=[0],graph='layer',evidence=['S1']),dict(id='special',layer_indices=[1],graph='alternate',evidence=['S1'])]
    return dict(schema_version=1,delivery_scope='full_model',stacks=[dict(id='decoder',from_ledger_variants=True)],components=[]),ledger


def report(ledger,include=None):
    body=[]
    for g in ledger['graphs']:
        if include is not None and g['id'] not in include:continue
        body.append('<svg>')
        for n in g['nodes']:body.append(f'<g data-semantic-ref="{g["id"]}:{n["id"]}"><text>{n["op"]}</text></g>')
        body.append('</svg><table>')
        for n in g['nodes']:body.append(f'<tr><td data-operator-ref="{g["id"]}:{n["id"]}">{n["op"]}</td></tr>')
        body.append('</table>')
    return ''.join(body)


class CoverageTests(unittest.TestCase):
    def test_single_layer_report_fails_full_model_delivery(self):
        p,d=fixture();r=validate(p,d,report(d,['layer']))
        self.assertEqual(r['status'],'fail')
        self.assertEqual(r['incomplete_graphs'],['alternate'])

    def test_all_variants_pass_without_duplicating_identical_layers(self):
        p,d=fixture();d['expected_layer_count']=4;d['variants'][0]['layer_indices']=[0,1,2];d['variants'][1]['layer_indices']=[3]
        r=validate(p,d,report(d));self.assertEqual(r['status'],'pass')
        self.assertEqual(r['stacks'][0]['assigned'],4)

    def test_ledger_cannot_be_shrunk_to_preview_inventory(self):
        p,d=fixture();p['stacks']=[dict(id='decoder',count=1,variants=d['variants'][:1],evidence=['S1'])]
        self.assertEqual(validate(p,d,report(d))['status'],'fail')

    def test_missing_table_is_not_covered_by_a_picture(self):
        p,d=fixture();html=report(d).replace('data-operator-ref','data-other')
        r=validate(p,d,html);self.assertEqual(r['status'],'fail')
        self.assertTrue(all(g['missing_operator_rows'] for g in r['graphs']))

    def test_empty_svg_markers_and_text_outside_svg_do_not_count(self):
        p,d=fixture();html=report(d).replace('<text>input</text>','')
        self.assertEqual(validate(p,d,html)['status'],'fail')
        self.assertEqual(validate(p,d,report(d).replace('<svg>','<div>').replace('</svg>','</div>'))['status'],'fail')

    def test_composite_and_scan_bodies_must_be_delivered(self):
        p,d=fixture()
        for gid in ('child','scan-body'):
            g=copy.deepcopy(d['graphs'][0]);g['id']=gid;d['graphs'].append(g)
        d['graphs'][0]['nodes'][1].update(kind='composite',subgraph='child')
        d['graphs'][2]['nodes'][1]['iteration']={'body_graph':'scan-body'}
        r=validate(p,d,report(d,['layer','alternate']))
        self.assertEqual(r['incomplete_graphs'],['child','scan-body'])
        self.assertEqual(validate(p,d,report(d))['status'],'pass')

    def test_independent_encoder_stack_has_its_own_indices(self):
        p,d=fixture();p['stacks'].append(dict(id='vision',count=3,evidence=['S1'],variants=[dict(id='vision-block',layer_indices=[0,1,2],graph='alternate',evidence=['S1'])]))
        self.assertEqual(validate(p,d,report(d))['status'],'pass')
        p['stacks'][-1]['variants'][0]['layer_indices']=[0,2]
        self.assertEqual(validate(p,d,report(d))['status'],'fail')

    def test_missing_present_component_fails(self):
        p,d=fixture();g=copy.deepcopy(d['graphs'][0]);g['id']='head';d['graphs'].append(g)
        p['components']=[dict(id='head',presence='present',graph='head',evidence=['S1'])]
        self.assertEqual(validate(p,d,report(d,['layer','alternate']))['status'],'fail')

    def test_absent_requires_evidence_unknown_remains_partial(self):
        p,d=fixture();p['components']=[dict(id='draft',presence='absent',reason='configuration disables it',evidence=['S1'])]
        self.assertEqual(validate(p,d,report(d))['status'],'pass')
        p['components'][0]['presence']='unknown'
        self.assertEqual(validate(p,d,report(d))['status'],'partial')
        p['components'][0]['evidence']=[]
        self.assertEqual(validate(p,d,report(d))['status'],'fail')

    def test_preview_can_never_be_full_pass(self):
        p,d=fixture();p.update(delivery_scope='partial',scope_reason='user requested one layer')
        self.assertEqual(validate(p,d,report(d,['layer']))['status'],'partial')
        self.assertEqual(validate(p,d,report(d))['status'],'partial')

    def test_unknown_html_refs_fail(self):
        p,d=fixture();html=report(d)+'<svg><g data-semantic-ref="wrong:N"><text>N</text></g></svg>'
        self.assertEqual(validate(p,d,html)['status'],'fail')

    def test_duplicate_and_out_of_range_positions_fail(self):
        p,d=fixture();d['variants'][1]['layer_indices']=[0,3]
        self.assertEqual(validate(p,d,report(d))['status'],'fail')

    def test_definitions_are_not_delivered_nodes(self):
        p,d=fixture();html=report(d).replace('<svg>','<svg><defs>').replace('</svg>','</defs></svg>')
        self.assertEqual(validate(p,d,html)['status'],'fail')

    def test_accessibility_title_is_not_visible_node_content(self):
        p,d=fixture();html=report(d).replace('<text>','<title>').replace('</text>','</title>')
        self.assertEqual(validate(p,d,html)['status'],'fail')

if __name__=='__main__':unittest.main()
