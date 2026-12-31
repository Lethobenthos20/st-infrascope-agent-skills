"""Regression checks for precision, accounting and unavailable PMU, without real captures."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path

ROOT=Path(__file__).parent
class ProfileMathTests(unittest.TestCase):
 def module(self):
  p=ROOT/'profile_math.py'
  self.assertTrue(p.exists(),'portable accounting helper is not implemented')
  spec=importlib.util.spec_from_file_location('profile_math',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
 def test_epoch_precision(self):
  m=self.module();self.assertEqual(m.to_ns('1794455244110188.951','us'),1794455244110188951)
  with self.assertRaises(ValueError):m.to_ns('0.0001','us')
 def test_union_and_overlap(self):
  m=self.module();self.assertEqual(m.union_ns([(0,300),(200,400),(300,600),(450,700),(700,800)]),800)
  self.assertEqual(m.union_ns([(0,100),(300,400)]),200)
 def test_weighted_ratio_and_unavailable(self):
  m=self.module();rows=[{'duration_ns':100,'pmu':{'aic_mac_ratio':'.1','aicore_time(us)':'300'}},{'duration_ns':100,'pmu':{'aic_mac_ratio':'.8','aicore_time(us)':'250'}},{'duration_ns':100,'pmu':{'aic_mac_ratio':'.2','aicore_time(us)':'200'}},{'duration_ns':100,'pmu':{'aic_mac_ratio':'0','aicore_time(us)':'0'}},{'duration_ns':100,'pmu':{'aic_mac_ratio':'N/A','aicore_time(us)':'10'}}]
  r=m.metric(rows,'aic_mac_ratio','aicore_time(us)');self.assertAlmostEqual(r['value'],.36);self.assertEqual(r['valid_count'],3);self.assertEqual(r['coverage_pct'],60)
  self.assertIsNone(m.metric(rows[3:],'aic_mac_ratio','aicore_time(us)')['value'])
 def test_layer_span_is_not_union_or_type_envelope(self):
  m=self.module();c={'id':'gaps','window_ns':['0','1000'],'events':[{'id':1,'start_ns':'0','duration_ns':'100','type':'a','category':'compute'},{'id':2,'start_ns':'400','duration_ns':'100','type':'b','category':'compute'},{'id':3,'start_ns':'800','duration_ns':'100','type':'a','category':'compute'},{'id':4,'start_ns':'0','duration_ns':'1000','type':'helper','category':'scheduler'}],'layers':[{'id':'l1','type':'X','rows':[1,2]},{'id':'l2','type':'X','rows':[3]}]}
  r=m.analyze(c);g=r['layer_types'][0];self.assertEqual(g['total_span_ns'],600);self.assertEqual(g['mean_span_ns'],300);self.assertEqual(g['cycle_pct'],60);self.assertEqual(r['kernel_sum_ns'],300);self.assertEqual(r['kernel_union_ns'],300)
 def test_overlap_and_cache_validation(self):
  m=self.module();c={'id':'bad','window_ns':['0','10'],'events':[{'id':1,'start_ns':'0','duration_ns':'10','type':'x','category':'compute'}],'layers':[{'id':'a','type':'X','rows':[1]},{'id':'b','type':'Y','rows':[1]}]}
  with self.assertRaises(ValueError):m.analyze(c)
  c['layers']=[];c['events'][0]['cache']={'access':'W'}
  with self.assertRaises(ValueError):m.analyze(c)
 def test_clipping_context_and_partial_layer(self):
  m=self.module();c={'id':'clip','window_ns':['100','200'],'events':[{'id':1,'start_ns':'50','duration_ns':'100','type':'a','category':'compute','pmu':{'aic_mac_ratio':'.9','aicore_time(us)':'1'}},{'id':2,'start_ns':'110','duration_ns':'80','type':'b','category':'compute','semantic':False}],'layers':[{'id':'partial','type':'X','rows':[1]}]}
  r=m.analyze(c);self.assertEqual(r['kernel_sum_ns'],50);self.assertEqual(r['partial_layer_count'],1);self.assertEqual(r['layer_types'],[]);self.assertIsNone(r['hotspots'][0]['metrics']['aic_mac_ratio']['value']);self.assertEqual(len(r['events']),2)
 def test_json_timestamp_strings_and_zero_ratio(self):
  m=self.module();c={'id':'epoch','window_ns':['1794455244110188950','1794455244110189950'],'events':[{'id':1,'start_ns':'1794455244110188951','duration_ns':'999','type':'x','category':'compute','pmu':{'aic_mac_ratio':'0','aicore_time(us)':'1'}}]}
  r=m.analyze(c);self.assertEqual(r['events'][0]['start_ns'],1);self.assertIsInstance(r['window_ns'][0],str);self.assertEqual(r['hotspots'][0]['metrics']['aic_mac_ratio']['value'],0)
 def test_hotspots_separate_main_mtp_with_explicit_denominators(self):
  m=self.module();c={'id':'scopes','window_ns':['0','1000'],'events':[{'id':1,'start_ns':'0','duration_ns':'100','type':'MatMul','category':'compute'},{'id':2,'start_ns':'100','duration_ns':'100','type':'Norm','category':'compute'},{'id':3,'start_ns':'800','duration_ns':'200','type':'MatMul','category':'compute'}],'layers':[{'id':'main1','type':'GDN','scope':'main','rows':[1,2]},{'id':'mtp1','type':'QSA','scope':'MTP','rows':[3]}]}
  r=m.analyze(c);matmuls=[h for h in r['hotspots'] if h['type']=='MatMul'];self.assertEqual(len(matmuls),2)
  main=next(h for h in matmuls if h['scope']=='main');mtp=next(h for h in matmuls if h['scope']=='MTP')
  self.assertEqual(main['share_pct'],50);self.assertEqual(mtp['share_pct'],100);self.assertEqual(main['cycle_kernel_share_pct'],25);self.assertEqual(main['scope_kernel_sum_ns'],200);self.assertEqual(r['scope_kernel_sum_ns'],{'main':200,'MTP':200})

class AccountingUpgradeTests(unittest.TestCase):
 module = ProfileMathTests.module
 def fixture(self):
  events=[]
  for i,(start,duration,category) in enumerate([(0,100,'compute'),(300,100,'compute'),(50,200,'comm'),(500,200,'compute'),(800,100,'compute')],1):
   events.append(dict(id=i,start_ns=str(1000+start),duration_ns=str(duration),type='Op',name='kernel',category=category,shape={'input':[1,2],'output_dtype':'BF16'},source={'model_id':'m1'}))
  events[0]['cache']={'access':'R','object':'KV','evidence':'test'}
  return dict(id='upgrade',window_ns=['1000','2000'],events=events,layers=[dict(id='a',type='X',parent_type='P',rows=[1,2,3]),dict(id='b',type='X',parent_type='P',rows=[4]),dict(id='c',type='Y',parent_type='P',rows=[5])],stages=[dict(id='s',name='stage',rows=[1,2],layer_id='a',evidence='synthetic')])
 def test_stage_active_gaps_are_relative(self):
  r=self.module().analyze(self.fixture());s=r['stages'][0]
  self.assertEqual(s['active_intervals_ns'],[[0,100],[300,400]])
  self.assertEqual((s['union_ns'],s['span_ns'],s['gap_ns'],s['kernel_sum_ns']),(200,400,200,200))
 def test_views_parent_ownership_and_representatives(self):
  r=self.module().analyze(self.fixture());views=r['hotspot_views']
  p=next(v for v in views if v['kind']=='parent_type');x=next(v for v in views if v['kind']=='layer_type' and v['layer_type']=='X')
  self.assertEqual(p['denominator_ns'],700);self.assertEqual(set(p['rows']),{1,2,3,4,5})
  self.assertEqual(x['denominator_ns'],700);self.assertEqual(x['view_sum_ns'],600);self.assertEqual(sum(h['sum_ns'] for h in p['hotspots']),700)
  parent=next(t for t in r['layer_types'] if t['is_parent'])
  self.assertEqual(parent['representative_layer_id'],'b');self.assertEqual(parent['child_types'],['X','Y'])
 def test_exact_shapes_model_missing_and_same_side_metrics(self):
  c=self.fixture();c['events'][0]['pmu']={'aic_mac_ratio':'.1','aicore_time(us)':'1','aiv_vec_ratio':'.8','aiv_time(us)':'3'}
  c['events'][1]['pmu']={'aic_mac_ratio':'.9','aicore_time(us)':'3','aiv_vec_ratio':'.2','aiv_time(us)':'1'}
  c['events'][3]['shape']['output_dtype']='FP32';c['events'][4]['source']['model_id']='m2'
  r=self.module().analyze(c);v=next(v for v in r['hotspot_views'] if v['kind']=='scope');g=next(g for g in v['shape_groups'] if set(g['rows'])=={1,2})
  self.assertEqual(g['n'],2);self.assertEqual(g['p95_ns'],100);self.assertAlmostEqual(g['metrics']['aic_mac_ratio']['value'],.7);self.assertAlmostEqual(g['metrics']['aiv_vec_ratio']['value'],.65)
  self.assertIn('shape.output',g['missing_fields']);self.assertEqual(sum(x['sum_ns'] for x in g['candidate_statistics']),200)
  self.assertEqual(len(v['shape_groups']),4)
 def test_overlap_short_cache_and_concentration_denominators(self):
  c=self.fixture();c['analysis_options']={'short_kernel_threshold_ns':'150'}
  r=self.module().analyze(c);d=next(v for v in r['hotspot_views'] if v['kind']=='scope')['diagnostics']
  self.assertEqual(d['communication']['overlap_ns'],50);self.assertEqual(d['communication']['comm_exposed_ns'],150)
  self.assertEqual(d['communication']['window_uncovered_ns'],350)
  self.assertEqual(d['short_kernels']['sum_ns'],300);self.assertEqual(d['short_kernels']['denominator_ns'],700);self.assertEqual(d['short_kernels']['threshold_ns'],150)
  self.assertEqual(d['cache']['confirmed_sum_ns'],100);self.assertEqual(d['concentration']['top5']['sum_ns'],700)
  self.assertEqual(d['concentration']['pareto80']['hotspot_count'],2)
 def test_empty_views_and_invalid_short_threshold(self):
  m=self.module();c={'id':'empty','window_ns':['0','1'],'events':[]}
  v=m.analyze(c)['hotspot_views'];self.assertEqual(len(v),1);self.assertEqual(v[0]['id'],'cycle');self.assertEqual(v[0]['view_sum_ns'],0)
  c['analysis_options']={'short_kernel_threshold_ns':'-1'}
  with self.assertRaises(ValueError):m.analyze(c)
 def test_tail_arbitrary_shape_fields_and_partial_view(self):
  c={'id':'tail','window_ns':['0','10000'],'events':[],'report':{'title':'Adapter interpretation'}}
  for i in range(22):
   shape={k:'synthetic' for k in ('input','output','input_dtype','output_dtype','input_format','output_format','core','block','mix_block')};shape['custom']={'tiling':1}
   c['events'].append(dict(id=i,start_ns=str(i*200),duration_ns=str(100 if i==19 else 10),name='same',type='op',category='compute',shape=shape,source={'model_id':1}))
  c['events'][20]['shape']['custom']['tiling']=2
  c['events'][21]['shape']['custom']['tiling']=None
  c['layers']=[dict(id='partial',type='X',rows=list(range(22)),complete=False)]
  r=self.module().analyze(c);v=r['hotspot_views'][0];g=next(g for g in v['shape_groups'] if g['n']==20)
  self.assertEqual(g['eligible_shape_tail']['rows'],[19]);self.assertEqual(g['longest_row'],19)
  self.assertEqual(len(v['shape_groups']),3);self.assertEqual(r['layer_types'],[])
  self.assertEqual(next(v for v in r['hotspot_views'] if v['kind']=='layer_type')['view_sum_ns'],310)
  self.assertEqual(r['report'],c['report'])
 def test_missing_shape_blocks_automatic_tail_claim(self):
  c={'id':'missing','window_ns':['0','10000'],'events':[]}
  for i in range(20):
   c['events'].append(dict(id=i,start_ns=str(i*200),duration_ns=str(100 if i==19 else 10),name='same',type='op',category='compute',source={'model_id':1}))
  g=self.module().analyze(c)['hotspot_views'][0]['shape_groups'][0]
  self.assertFalse(g['eligible_shape_tail']['eligible'])
  self.assertEqual(g['eligible_shape_tail']['rows'],[])
  self.assertIn('missing',g['eligible_shape_tail']['reason'])
 def test_unavailable_shape_value_is_missing(self):
  c=self.fixture();c['events'][0]['shape']['input']='N/A'
  g=next(g for g in self.module().analyze(c)['hotspot_views'][0]['shape_groups'] if 1 in g['rows'])
  self.assertIn('shape.input',g['missing_fields'])
 def test_generic_chunk_series_and_pipeline_recurrence(self):
  m=self.module()
  chunks=[
   {'tokens':4096,'span_ns':'2500000','compute_ns':'900000','history_dep_ns':'100000','history_indep_ns':'800000'},
   {'tokens':4096,'span_ns':'150000','compute_ns':'140000','history_dep_ns':'40000','history_indep_ns':'100000'},
   {'tokens':4096,'span_ns':'160000','compute_ns':'150000','history_dep_ns':'50000','history_indep_ns':'100000'},
   {'tokens':4096,'span_ns':'170000','compute_ns':'160000','history_dep_ns':'60000','history_indep_ns':'100000'},
   {'tokens':12,'span_ns':'25000','compute_ns':'20000','history_dep_ns':'5000','history_indep_ns':'15000'},
  ]
  series=m.analyze_chunk_series(chunks)
  self.assertEqual(series['modal_tokens'],4096)
  self.assertEqual(series['warmup_indices'],[0])
  self.assertEqual(series['tail_index'],4)
  self.assertEqual(series['steady_indices'],[1,2,3])
  self.assertEqual(series['representative_index'],2)
  self.assertEqual(series['context_scaling']['history_dep_growth_ns'],20000)
  sched=m.simulate_pipeline_schedule([[100,100,100],[100,100,100],[150,150,150]])
  self.assertEqual(sched['total_span_ns'],650)
  self.assertEqual(sched['bottleneck_stage'],2)
  self.assertAlmostEqual(sched['stage_imbalance_pct'][2],50.0)
  self.assertEqual(sched['tracks'][1][0]['downstream_backpressure_ns'],0)
  self.assertEqual(sched['tracks'][1][1]['downstream_backpressure_ns'],50)
  opt=m.simulate_pipeline_schedule([[100,100,100],[100,100,100],[150,150,150]],stage_scale_factors=[1,1,'0.6666667'])
  self.assertLess(opt['total_span_ns'],sched['total_span_ns'])
 def test_cross_rank_skew_and_fused_moe_comm_v2(self):
  m=self.module()
  events=[
   {'x':4,'rank':'0','step':'0','role':'R','Name':'K','Duration(us)':'12','Start Time(us)':'100','sync_id':'A'},
   {'x':4,'rank':'1','step':'0','role':'R','Name':'K','Duration(us)':'2','Start Time(us)':'110','sync_id':'A'},
   {'x':4,'rank':'1','step':'1','role':'R','Name':'K','Duration(us)':'1','Start Time(us)':'300','sync_id':'A'},
   {'x':4,'rank':'0','step':'2','role':'R','Name':'K','Duration(us)':'12','Start Time(us)':'100','sync_id':'A'},
   {'x':4,'rank':'1','step':'2','role':'R','Name':'K','Duration(us)':'2','Start Time(us)':'310','sync_id':'A'},
  ]
  skew=m.analyze_cross_rank_skew(events,['0','1'],'20','us')
  self.assertEqual([r['status'] for r in skew['records']],['matched','missing_or_duplicate','outside_window'])
  self.assertEqual(skew['records'][0]['end_span_ns'],0)
  self.assertEqual(skew['records'][0]['last_enter_rank'],'1')
  self.assertEqual(skew['records'][0]['shortest_duration_rank'],'1')
  self.assertEqual(skew['records'][0]['wait_skew_hint'],'upstream_straggler_wait')
  base=m.account_fused_moe_comm(2048,2560,1280,640,128,10,ep_degree=4,metadata_bytes=25168,duration_us=1700,hbm_gbps=1400,cube_tflops=865.0752)
  self.assertEqual(base['logical_bytes'],355394128)
  self.assertEqual(base['effective_cube_flops'],201326592000)
  self.assertEqual(base['gm_scenario_bytes'],805134928)
  self.assertIsNone(base['remote_tx_bytes'])
  for mode,expected_tx in enumerate([119439360,73236480,94961664,48168960]):
   res=m.account_fused_moe_comm(2048,2560,1280,640,128,10,ep_degree=4,metadata_bytes=25168,dedup_mode=mode,return_mode='MTE_BF16',weights_prefetch=False,duration_us=1700)
   self.assertEqual(res['remote_tx_bytes'],expected_tx)
   self.assertIsNone(res['comm_utilization_pct'])
  with self.assertRaises(ValueError):
   m.account_fused_moe_comm(2048,2560,1280,640,128,10,ep_degree=4,dedup_mode=0,return_mode='unknown',weights_prefetch=False)

if __name__=='__main__':unittest.main()
