import json, sys

path = sys.argv[1]
rows = [json.loads(line) for line in open(path)]
gpu = [int(r['gpu'].split(',')[0]) for r in rows]
cpu = [int(r['gpu'].split(',')[1]) for r in rows]
summed_rss = [sum(p['rss'] for p in r['processes']) for r in rows]
main_rss = [r['processes'][0]['rss'] for r in rows if r['processes']]
processes = {}
for row in rows:
    for p in row['processes']:
        processes[p['pid']] = p
summary = {'samples':len(rows), 'sampling_duration_seconds':rows[-1]['time']-rows[0]['time'],
           'gpu_memory_max_mib_sampled':max(gpu), 'gpu_utilization_mean_percent_sampled':sum(cpu)/len(cpu),
           'main_rss_peak_bytes_sampled':max(main_rss),
           'sum_process_rss_peak_bytes_sampled':max(summed_rss),
           'sum_process_rss_caveat':'May double-count memory shared between workers.',
           'cpu_seconds_sum_last_seen':sum(p['cpu_seconds'] for p in processes.values()),
           'read_bytes_sum_last_seen':sum(p['read_bytes'] for p in processes.values()),
           'write_bytes_sum_last_seen':sum(p['write_bytes'] for p in processes.values()),
           'io_caveat':'Linux per-process read_bytes/write_bytes, not necessarily network filesystem traffic; workers may be missed between samples.'}
with open(path.replace('resources.jsonl','resource_summary.json'),'w') as f:json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))
