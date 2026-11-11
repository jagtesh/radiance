import json,pathlib
root=pathlib.Path('/opt/radiance/results/native-image-capacity-20261111/load-phase-profile')
for folder in [root,root/'quiescent']:
 p=folder/'profile-on.log'
 if not p.exists():continue
 lines=p.read_text().splitlines();events=[json.loads(s.split('load-profile-event ',1)[1]) for s in lines if 'load-profile-event ' in s]
 if not events:continue
 def group(phase):return [e for e in events if e['phase']==phase]
 def end(e):return e['start_ns']+e['wall_ns']
 def stats(es):
  if not es:return None
  intervals=sorted((e['start_ns'],end(e)) for e in es);union=0;a,b=intervals[0]
  for c,d in intervals[1:]:
   if c>b:union+=b-a;a,b=c,d
   else:b=max(b,d)
  union+=b-a
  return {'count':len(es),'bytes':sum(e['bytes'] for e in es),'summed_worker_wall_seconds':sum(e['wall_ns'] for e in es)/1e9,'summed_worker_cpu_seconds':sum(e['thread_cpu_ns'] for e in es)/1e9,'first_start_seconds':intervals[0][0]/1e9,'last_end_seconds':max(end(e) for e in es)/1e9,'bounding_window_seconds':(max(end(e) for e in es)-intervals[0][0])/1e9,'interval_union_seconds':union/1e9}
 relayout=group('cpu_relayout');start=group('load_weights')[0]['start_ns'];finish=end(group('load_weights')[0]);last_layout=max(end(e) for e in relayout);last_read=max(end(e) for e in group('container_read'));last_copy=max(end(e) for e in group('window_memcpy'))
 report={'startup_wall_seconds':group('engine_start')[0]['wall_ns']/1e9,'load_weights_wall_seconds':group('load_weights')[0]['wall_ns']/1e9,'cpu_relayout':stats(relayout),'by_layout':{suffix:stats([e for e in relayout if e['name'].endswith(suffix)]) for suffix in ['.weight','.scale','.ref']},'phases':{ph:stats(group(ph)) for ph in sorted(set(e['phase'] for e in events))},'timeline':{'load_start_seconds':start/1e9,'load_end_seconds':finish/1e9,'last_read_end_seconds':last_read/1e9,'last_input_copy_end_seconds':last_copy/1e9,'last_cpu_layout_end_seconds':last_layout/1e9,'cpu_layout_finishes_after_last_read_seconds':(last_layout-last_read)/1e9,'cpu_layout_finishes_after_last_input_copy_seconds':(last_layout-last_copy)/1e9,'load_tail_after_last_cpu_layout_seconds':(finish-last_layout)/1e9},'caveats':['Interval unions show when at least one hook ran; they are not an isolated counterfactual critical-path contribution.','Summed worker wall includes parallelism; summed thread CPU excludes waits. Nested phase sums are not additive.','Upload submission and existing wait timings are not device DMA durations.','External process-spawn-to-health is recorded separately in runs.json.']}
 (folder/'analysis.json').write_text(json.dumps(report,indent=2)+'\n');print(folder.name,json.dumps({k:report[k] for k in ['startup_wall_seconds','load_weights_wall_seconds','cpu_relayout','by_layout','timeline']},indent=2))
