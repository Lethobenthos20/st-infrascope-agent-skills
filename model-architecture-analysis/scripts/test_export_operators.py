import unittest
import copy,re
from export_operators import anchor, rows, html_tables, port_html, ordered_nodes, stage_nodes
from test_report_contract import sample

class ExportTests(unittest.TestCase):
    def test_ambiguous_dash_ids_have_distinct_anchors(self):
        self.assertNotEqual(anchor("a-b", "c"), anchor("a", "b-c"))

    def test_export_preserves_both_residual_inputs(self):
        records = list(rows(sample()))
        self.assertEqual(len(records), 4)
        self.assertIn('"skip"', records[2]["inputs"])
        self.assertIn('"branch"', records[2]["inputs"])

    def test_five_column_html_preserves_residual_inputs(self):
        result=html_tables(sample())
        self.assertEqual(result.count('<th>'),5)
        self.assertIn('skip:',result)
        self.assertIn('branch:',result)
        self.assertIn('operator-detail',result)

    def test_redundant_axis_text_removed_but_physical_layout_retained(self):
        self.assertNotIn('布局',port_html({'x':{'shape':['N',8],'dtype':'BF16','layout':'N×8'}}))
        result=port_html({'x':{'shape':['N',8],'dtype':None,'layout':'blocked NC1HWC0'}})
        self.assertIn('blocked NC1HWC0',result)
        self.assertIn('dtype待核验',result)

    def test_figure_and_evidence_links_preserve_semantic_identity(self):
        data=sample();graph=data['graphs'][0];node=graph['nodes'][0]
        node['evidence']=['SRC'];ref=graph['id']+':'+node['id']
        result=html_tables(data,{ref:[{'label':'A3','href':'#fig-A3'}]},{'SRC':'#source-SRC'})
        self.assertIn('data-operator-ref="'+ref+'"',result)
        self.assertIn('href="#fig-A3">A3</a>',result)
        self.assertIn('href="#source-SRC">[SRC]</a>',result)

    def test_rendered_metadata_escapes_untrusted_labels(self):
        data=sample();graph=data['graphs'][0];node=graph['nodes'][0]
        ref=graph['id']+':'+node['id'];node['state_access']=[{'object':'<cache>','mode':'RW'}]
        result=html_tables(data,{ref:[{'label':'<A>','href':'#fig"quoted'}]})
        self.assertIn('&lt;cache&gt;',result);self.assertNotIn('<cache>',result)
        self.assertIn('&lt;A&gt;',result);self.assertIn('#fig&quot;quoted',result)

    def test_appended_producer_is_shown_before_consumer(self):
        graph={'id':'late-norm','nodes':[{'id':'X'},{'id':'OUT'},{'id':'NORM'}],
               'edges':[{'from':'X:y','to':'NORM:x'},{'from':'NORM:y','to':'OUT:x'}]}
        self.assertEqual([n['id'] for n in ordered_nodes(graph)],['X','NORM','OUT'])

    def test_cyclic_table_order_is_rejected(self):
        graph={'id':'cycle','nodes':[{'id':'a'},{'id':'b'}],
               'edges':[{'from':'a:y','to':'b:x'},{'from':'b:y','to':'a:x'}]}
        with self.assertRaises(ValueError):ordered_nodes(graph)

    def test_compact_cells_keep_evidence_without_paragraph_margins(self):
        data=sample()
        for n in data['graphs'][0]['nodes']:n['evidence']=['SRC']
        result=html_tables(data,source_links={'SRC':'#src'})
        tbody=result.split('<tbody>',1)[1].split('</tbody>',1)[0]
        self.assertNotIn('class="src"',tbody)
        self.assertNotIn('<div',tbody)
        self.assertEqual(result.count('href="#src"'),1)
        self.assertIn('共同依据',result)
        self.assertIn('class="stage"',result)

    def test_stages_reject_lost_nodes_and_reversed_dependencies(self):
        g={'id':'g','nodes':[{'id':'x'},{'id':'n'},{'id':'y'}],
           'edges':[{'from':'x:y','to':'n:x'},{'from':'n:y','to':'y:x'}]}
        for ids in [['x','y'],['x','n','n','y'],['y','n','x']]:
            with self.assertRaises(ValueError):stage_nodes(g,[{'label':'stage','nodes':ids}])
        self.assertEqual([n['id'] for _,ns in stage_nodes(g,[{'label':'in','nodes':['x','n']},{'label':'out','nodes':['y']}]) for n in ns],['x','n','y'])

    def test_combined_table_uses_continuous_step_numbers(self):
        data=sample();other=copy.deepcopy(data['graphs'][0]);other['id']='second'
        data['graphs'].append(other)
        result=html_tables(data,combine=True)
        numbers=re.findall(r'data-operator-ref="[^"]+" title="[^"]+">(\d+)</span>',result)
        self.assertEqual(numbers,[str(i) for i in range(1,len(numbers)+1)])
        self.assertEqual(result.count('<table'),1)

if __name__ == "__main__": unittest.main()
