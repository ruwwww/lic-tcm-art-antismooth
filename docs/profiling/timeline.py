"""Summarize single-process, single-stream Nsight Systems SQLite captures."""
import csv
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def rows(path):
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    ranges = db.execute('SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL AND text IS NOT NULL ORDER BY start').fetchall()
    stages = {'encode', 'decode', 'train', 'frozen', 'synthesis', 'loss', 'backward', 'update'}
    spans = {s: end - start for start, end, s, tid in ranges if s in stages}
    totals = {s: Counter() for s in spans}
    streams = set()
    for kind in ('KERNEL', 'MEMCPY', 'MEMSET'):
        if not db.execute('SELECT 1 FROM sqlite_master WHERE name=?', ('CUPTI_ACTIVITY_KIND_' + kind,)).fetchone():
            continue
        name = '(SELECT value FROM StringIds WHERE id=k.shortName)' if kind == 'KERNEL' else 'NULL'
        query = f'''SELECT r.start, r.globalTid, k.end-k.start, k.streamId, {name}
                    FROM CUPTI_ACTIVITY_KIND_{kind} k LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
                    ON k.correlationId = r.correlationId'''
        for start, tid, duration, stream, kernel in db.execute(query):
            streams.add(stream)
            # Autograd can enqueue backward kernels from a worker thread while
            # the main thread waits in backward(). Only outer stages span threads.
            labels = [s for a, b, s, t in ranges if (t == tid or s in stages) and a <= start < b]
            stage = next((s for s in labels if s in spans), None)
            if stage is None:
                raise ValueError(f'Unattributed {kind} at {start}')
            counts = totals[stage]
            counts[kind] += duration
            if kind == 'KERNEL':
                counts['launches'] += 1
                if kernel in {'_attention', 'softmax_warp_backward', 'multi_tensor_apply_kernel'}:
                    counts[kernel] += duration
                for label in labels:
                    if label != stage:
                        counts[label] += duration
                if any(s.endswith('.msa') for s in labels):
                    counts['msa'] += duration
                if any(s.startswith(('g_a.', 'g_s.')) and s.endswith('.msa') for s in labels):
                    counts['image_msa'] += duration
            elif kind == 'MEMCPY':
                counts['copy_count'] += 1
    for start, end, api in db.execute("""SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_RUNTIME
                                        JOIN StringIds ON nameId = id"""):
        for a, b, label, _ in ranges:
            if label in stages and a <= start < b:
                if 'LaunchKernel' in api:
                    totals[label]['launch_api'] += end - start
                if 'MemcpyAsync' in api:
                    totals[label]['copy_api'] += end - start
                if 'Synchronize' in api:
                    totals[label]['sync_api'] += end - start
                break
    if len(streams) != 1:
        raise ValueError(f'Expected one stream, saw {streams}')
    for stage, counts in totals.items():
        for key in ['KERNEL', 'MEMCPY', 'MEMSET', 'launches', 'copy_count']:
            counts[key] += 0
        counts['host_range'] = spans[stage]
        for key, n in counts.items():
            unit = 'count' if key in ('launches', 'copy_count') else 'ms'
            yield path.stem, stage, key, unit, n if unit == 'count' else round(n / 1e6, 6)
    db.close()


writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(('capture', 'stage', 'metric', 'unit', 'value'))
for filename in sys.argv[1:]:
    writer.writerows(rows(Path(filename)))
