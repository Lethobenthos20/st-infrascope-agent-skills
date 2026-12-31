import json
import unittest
from render_qwen_style import ASSETS, Diagram, render_report, wrap, table


class StyleRegression(unittest.TestCase):
    def setUp(self):
        self.flow=json.loads((ASSETS/'example-flow.json').read_text(encoding='utf-8'))
        self.report=json.loads((ASSETS/'example-report.json').read_text(encoding='utf-8'))

    def test_local_style_override_is_rejected(self):
        self.report['chapters'][0]['html']+='<style>body{background:purple}</style>'
        with self.assertRaisesRegex(ValueError,'frozen CSS'):
            render_report(self.report)

    def test_reference_stage_band_is_allowed_without_general_style_override(self):
        fragment=table(['#','算子名称','输入 Shape','输出 Shape','功能描述'],
                       [dict(stage='读取',color='#edf3ff'),['1','norm','[N,H]','[N,H]','归一化']],operators=True)
        self.report['chapters'][0]['html']+=fragment
        self.assertIn('style="background:#edf3ff"',render_report(self.report))
        self.report['chapters'][0]['html']+='<td style="background:#edf3ff">outside stage</td>'
        with self.assertRaisesRegex(ValueError,'frozen CSS'):render_report(self.report)
        with self.assertRaises(ValueError):table(['#']*5,[dict(stage='bad',color='red')],operators=True)

    def test_overlapping_branches_are_rejected(self):
        other=self.flow['nodes'][1]
        other.update({k:self.flow['nodes'][0][k] for k in ('x','y','w','h')})
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            Diagram.from_dict(self.flow).svg()

    def test_long_content_never_silently_truncates(self):
        self.flow['nodes'][0]['lines']=['完整张量与算子说明必须保留'*200]
        with self.assertRaisesRegex(ValueError,'enlarge node'):
            Diagram.from_dict(self.flow).svg()
        s='很长的tensor_name_'*25
        self.assertEqual(''.join(wrap(s,20,250)),s)

    def test_continuation_endpoint_must_have_same_label(self):
        self.flow['links'][0]['token']='WRONG'
        with self.assertRaisesRegex(ValueError,'Continuation'):
            Diagram.from_dict(self.flow).svg()

    def test_valid_examples_are_standalone_and_linked(self):
        svg=Diagram.from_dict(self.flow).svg()
        report=render_report(self.report)
        self.assertIn(svg,report)
        self.assertNotIn('{{',report)
        self.assertNotIn('<script',report)
        self.assertNotIn('<link',report)
        self.assertIn('〔C1〕',report)

    def test_model_refs_must_exist_in_semantic_ledger(self):
        self.flow['nodes'][0]['ref']='real:X|real:R'
        diagram=Diagram.from_dict(self.flow)
        with self.assertRaisesRegex(ValueError,'Unknown semantic refs: real:R'):
            diagram.validate_refs({'graphs':[{'id':'real','nodes':[{'id':'X'}]}]})
        diagram.validate_refs({'graphs':[{'id':'real','nodes':[{'id':'X'},{'id':'R'}]}]})


if __name__=='__main__':
    unittest.main()
