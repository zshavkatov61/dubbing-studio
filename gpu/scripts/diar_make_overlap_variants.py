"""Full diarization outputs with a fixed overlap at every speaker handover, for the real episodes.
For each base system and each overlap d: A's end += d/2 and B's start -= d/2 at every handover A -> B (B starts within
0.5 s after A ends). Writes a normal result folder <base>__overlap<d>s (RTTM, segments, speaker transcript, metrics)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from diar_common import diar_items, read_rttm, results_dir, with_overlap, write_results  # noqa: E402

import argparse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--overlaps", default="0.2,1,2,4,8,16", help="comma list of fixed overlaps (s)")
ap.add_argument("--items", nargs="*", default=None, help="item folders (default: both real episodes)")
args = ap.parse_args()
BASES = ["offline/3D-Speaker__campp"]
OVERLAPS = [float(x) for x in args.overlaps.split(",")]
MAX_GAP = 0.5


for item in ([Path(p) for p in args.items] if args.items else diar_items("real")):
    for base in BASES:
        src = results_dir(item) / base
        if not (src / "diarization.rttm").exists():
            continue
        m0 = json.loads((src / "metrics.json").read_text())
        for d in OVERLAPS:
            turns, n = with_overlap(read_rttm(src / "diarization.rttm"), d, MAX_GAP)
            kind, name = base.split("/")
            write_results(item, kind, f"{name}__overlap{d:g}s", turns, dict(
                model=f"{m0.get('model')} + fixed {d:g} s overlap at every speaker handover",
                framework=m0.get("framework"), mode="offline", base_system=base, static_overlap_s=d,
                handovers_padded=n, overlap="static (post-processing)", max_speakers=m0.get("max_speakers"),
                license=m0.get("license"), load_seconds=m0.get("load_seconds"),
                processing_seconds=m0.get("processing_seconds"), gpu_peak_mb=m0.get("gpu_peak_mb")))
