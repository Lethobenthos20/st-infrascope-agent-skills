import unittest
from render_qwen_style import Diagram

def fixture():
    d=Diagram('test','1','test',1000,1000,'synthetic wiring regression')
    d.n('A',50,250,100,100,'A')
    d.n('B',350,250,100,100,'B')
    d.n('C',200,650,100,100,'C')
    return d

class WiringTests(unittest.TestCase):
    def codes(self,d):return {x['code'] for x in d.wire_audit()['issues']}

    def test_different_inputs_cannot_merge_outside_operator(self):
        d=fixture()
        d.e('A','C',via=[(100,500),(250,500)],tensor='ids')
        d.e('B','C',via=[(400,500),(250,500)],tensor='values')
        self.assertIn('wire_overlap',self.codes(d))

    def test_distinct_input_ports_are_valid(self):
        d=fixture()
        d.e('A','C',tf=.25,tensor='ids')
        d.e('B','C',tf=.75,tensor='values')
        self.assertEqual(d.wire_audit()['issues'],[])

    def test_declared_fanout_has_single_bus(self):
        d=Diagram('test','1','test',1000,1000,'synthetic')
        d.n('X',200,250,100,100,'X')
        d.n('A',50,550,100,100,'A');d.n('B',350,550,100,100,'B')
        d.fanout('X',['A','B'],430,'x')
        self.assertEqual(d.wire_audit()['issues'],[])
        d.edges[-1]['tensor']='wrong'
        self.assertIn('junction_tensor_mismatch',self.codes(d))

    def test_crossing_wire_is_not_a_junction(self):
        d=fixture();d.n('D',600,650,100,100,'D')
        d.e('A','D',via=[(100,500),(650,500)],tensor='x')
        d.e('B','C',via=[(400,580),(250,580)],tensor='y')
        self.assertIn('undeclared_contact',self.codes(d))

    def test_detached_or_inward_source_is_rejected(self):
        d=fixture();d.e('A','C',tensor='x');d.edges[0]['points'][0]=[100,340]
        self.assertIn('detached_endpoint',self.codes(d))
        d.edges[0]['points'][0]=[100,350];d.edges[0]['points'][1]=[100,300]
        self.assertIn('wrong_port_direction',self.codes(d))

    def test_wire_cannot_pass_through_label(self):
        d=fixture();d.e('A','C',tensor='x')
        d.label(90,420,'interfering label',size=20)
        self.assertIn('wire_through_label',self.codes(d))

    def test_tensor_identity_is_required(self):
        d=fixture();d.e('A','C')
        self.assertIn('missing_tensor',self.codes(d))

    def test_neighboring_input_arrowheads_need_clearance(self):
        d=fixture()
        d.e('A','C',tf=.4,tensor='ids')
        d.e('B','C',tf=.44,tensor='values')
        self.assertIn('arrow_overlap',self.codes(d))

    def test_group_headings_are_wire_obstacles(self):
        d=fixture();d.n('D',600,250,100,100,'D')
        d.e('A','D',sp='r',tp='l',tensor='x')
        d.group(180,276,300,250,'GROUP TITLE CROSSED')
        self.assertIn('wire_through_label',self.codes(d))

    def test_note_text_is_a_wire_obstacle(self):
        d=fixture();d.n('D',600,250,100,100,'D')
        d.e('A','D',sp='r',tp='l',tensor='x')
        d.note(278,'note crosses source-to-target wire')
        self.assertIn('wire_through_label',self.codes(d))

if __name__=='__main__':unittest.main()
