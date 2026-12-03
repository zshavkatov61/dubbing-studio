import shutil
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from dubbing.models import Job


class Command(BaseCommand):
    help = (
        "On the GPU host: remove work folders (<bench>/runs/studio_<uid>) of jobs that were deleted in the studio. "
        "Dry run unless --delete is given."
    )

    def add_arguments(self, parser):
        parser.add_argument("--delete", action="store_true", help="really delete (default: only list)")

    def handle(self, *args, delete=False, **opts):
        runs = Path(settings.DUBBING_BENCH_DIR).expanduser() / "runs"
        known = {j.hex[:12] for j in Job.objects.values_list("uid", flat=True)}
        total = 0
        for d in sorted(runs.glob("studio_*")):
            uid = d.name.removeprefix("studio_")
            if len(uid) != 12 or uid in known:  # the older FastAPI studio used 10-char ids: not ours, keep
                continue
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            total += size
            self.stdout.write(f"{'deleting' if delete else 'would delete'} {d} ({size / 2**30:.1f} GB)")
            if delete:
                shutil.rmtree(d)
        self.stdout.write(f"{'freed' if delete else 'would free'} {total / 2**30:.1f} GB")
