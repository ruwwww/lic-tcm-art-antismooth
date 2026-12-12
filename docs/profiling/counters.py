"""Extract the selected hardware counters from Nsight Compute raw CSV."""
import csv
import re
import sys
from pathlib import Path

metrics = {
    'duration_ns': 'gpu__time_duration.sum',
    'dram_pct': 'dram__throughput.avg.pct_of_peak_sustained_elapsed',
    'sm_pct': 'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'tensor_pct': 'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'occupancy_pct': 'sm__warps_active.avg.pct_of_peak_sustained_active',
    'l2_hit_pct': 'lts__t_sector_hit_rate.pct',
    'long_scoreboard_pct': 'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct',
    'issue_pct': 'smsp__issue_active.avg.pct_of_peak_sustained_active',
}
if len(sys.argv) == 1:
    print(','.join(metrics.values()))
else:
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['capture', 'id', 'module', 'grid', 'block', *metrics, 'kernel'])
    for file in sys.argv[1:]:
        with open(file) as source:
            reader = csv.DictReader(line for line in source if line.startswith('"'))
            units = next(reader)
            if units[metrics['duration_ns']] != 'ns':
                raise ValueError('Use --print-units base')
            label = next((key for key in reader.fieldnames if 'Push/Pop_Range' in key), None)
            for row in reader:
                ranges = re.findall(r'<default domain>:(.*?):', row.get(label, ''))
                writer.writerow([Path(file).stem.removesuffix('-ncu'), row['ID'], '/'.join(ranges),
                                 row['Grid Size'], row['Block Size'], *[row[m] for m in metrics.values()],
                                 row['Kernel Name']])
