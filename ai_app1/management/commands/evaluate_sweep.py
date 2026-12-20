"""python manage.py evaluate_sweep [--per-level 200] [--csv sweep.csv]

App vs no app at every fill level 0-100%, using the active GA model
(or equal weights if none). Prints a table for the report and can write a CSV.
"""
import csv

from django.core.management.base import BaseCommand

from ai_app1 import services
from ai_app1.engine import ga, lot


class Command(BaseCommand):
    help = "Evaluate search distance, acceptance and CO2 saved across fill levels 0-100%."

    def add_arguments(self, parser):
        parser.add_argument("--per-level", type=int, default=200)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--csv", default="")

    def handle(self, *args, **opts):
        weights = services.base_weights()
        self.stdout.write("Weights: " + ", ".join(f"{k}={v:.3f}" for k, v in zip(lot.FEATURES, weights)))
        rows = ga.sweep(weights, per_level=opts["per_level"], seed=opts["seed"])
        head = f"{'fill%':>5} {'no app m':>9} {'app m':>7} {'saved%':>7} {'accept%':>8} {'CO2 g':>6} {'time s':>7}"
        self.stdout.write(head)
        self.stdout.write("-" * len(head))
        for r in rows:
            acc = "-" if r["acceptance_pct"] is None else f"{r['acceptance_pct']:.1f}"
            self.stdout.write(f"{r['fill_pct']:>5} {r['no_app_m']:>9.1f} {r['app_m']:>7.1f} "
                              f"{r['saved_pct']:>7.1f} {acc:>8} {r['co2_saved_g']:>6.1f} {r['time_saved_s']:>7.1f}")
        if opts["csv"]:
            with open(opts["csv"], "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            self.stdout.write(self.style.SUCCESS(f"Wrote {opts['csv']}"))
