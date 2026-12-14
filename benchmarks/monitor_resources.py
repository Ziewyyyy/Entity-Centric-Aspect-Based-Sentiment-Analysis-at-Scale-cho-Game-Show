import argparse
import csv
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from statistics import mean
import psutil

p = argparse.ArgumentParser(description='Monitor system resources during ABSA benchmark')
p.add_argument('--label', default='500_comments')
p.add_argument('--interval', type=float, default=1)
p.add_argument('--duration', type=float, default=0, help='Seconds; 0 means until Ctrl+C')
p.add_argument('--output-dir', type=Path, default=Path('benchmarks/results'))
a = p.parse_args()
if a.interval <= 0 or a.duration < 0:
    p.error('Invalid interval or duration')
a.output_dir.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
label = ''.join(c for c in a.label if c.isalnum() or c in '_-') or 'run'
path = a.output_dir / f'{label}_{stamp}_resources.csv'
fields = ['cpu_percent','ram_used_gib','ram_percent','gpu_percent','vram_used_mib','vram_total_mib','vram_percent','gpu_temp_c']
values = {k: [] for k in fields}
smi = shutil.which('nvidia-smi')
if not smi:
    print('nvidia-smi not found; GPU metrics will be blank.')

def gpu():
    if not smi:
        return {}
    try:
        r = subprocess.run([smi, '-i', '0', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, check=True)
        nums = []
        for s in r.stdout.strip().splitlines()[0].split(','):
            try: nums.append(float(s.strip()))
            except ValueError: nums.append(None)
        u, used, total, temp = nums
        return dict(gpu_percent=u, vram_used_mib=used, vram_total_mib=total, vram_percent=100*used/total if used is not None and total else None, gpu_temp_c=temp)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}

print(f'Saving to {path}. Press Ctrl+C after benchmark finishes.')
psutil.cpu_percent(None)
start = time.monotonic()
try:
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['timestamp','elapsed_s']+fields)
        w.writeheader()
        while True:
            time.sleep(a.interval)
            ram = psutil.virtual_memory()
            row = dict(timestamp=datetime.now().astimezone().isoformat(), elapsed_s=round(time.monotonic()-start, 3), cpu_percent=psutil.cpu_percent(None), ram_used_gib=round((ram.total-ram.available)/1024**3,3), ram_percent=ram.percent)
            row.update(gpu())
            for k in fields:
                if row.get(k) is not None:
                    values[k].append(row[k])
            w.writerow(row)
            f.flush()
            print(f"{row['elapsed_s']:7.1f}s | CPU {row['cpu_percent']}% | RAM {row['ram_used_gib']} GiB | GPU {row.get('gpu_percent', 'N/A')}% | VRAM {row.get('vram_used_mib', 'N/A')} MiB")
            if a.duration and time.monotonic()-start >= a.duration:
                break
except KeyboardInterrupt:
    pass
summary = path.with_name(path.stem+'_summary.csv')
with summary.open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['metric','samples','average','minimum','maximum'])
    for k, v in values.items():
        stats = [round(mean(v),3), round(min(v),3), round(max(v),3)] if v else ['', '', '']
        w.writerow([k,len(v),*stats])
        print(k, stats)
print(f'Raw: {path}\nSummary: {summary}')
