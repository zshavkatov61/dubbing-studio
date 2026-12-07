import shutil

from django.core.management.base import BaseCommand

from dubbing import host


class Command(BaseCommand):
    help = (
        "On the GPU host: remove work folders (<bench>/runs/studio_<uid>) of jobs that were deleted in the studio. "
        "Dry run unless --delete is given. The GPU worker does this by itself within a minute of a Delete "
        "(DUBBING_DELETE_WORK_DIRS); this command is for when it is turned off or the worker is down."
    )

    def add_arguments(self, parser):
        parser.add_argument("--delete", action="store_true", help="really delete (default: only list)")

    def handle(self, *args, delete=False, **opts):
        total = 0
        for d in host.orphan_dirs():
            size = host.dir_bytes(d)
            total += size
            self.stdout.write(f"{'deleting' if delete else 'would delete'} {d} ({size / 2**30:.1f} GB)")
            if delete:
                shutil.rmtree(d)
        self.stdout.write(f"{'freed' if delete else 'would free'} {total / 2**30:.1f} GB")
