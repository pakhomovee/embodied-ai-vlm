"""The study viewer and portable export must work without the ML or SAPIEN runtime."""
import csv
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from so101.visualization.artifacts import load_progress, portable
from so101.visualization.progress import ASSETS, main, render


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def report(**extra):
    return dict({"task": "lift", "total": 1, "successes": 0, "pickup_rate_by_300": 0,
                 "seed_exclusions": {"verified": True, "manifest": "/private/source"},
                 "environment": {"hold_s": 3.0, "secret": "private-config"},
                 "execution": {"execute": 5, "temporal_ensemble": False},
                 "episodes": [{"seed": 9007199254740993, "reason": "timeout", "pickup_by_300": False,
                               "first_contact_s": 0., "video": "/private/video", "recording": "/private/images"}]},
                **extra)


class StudyResultsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.study = self.root / "study"
        self.run = self.study / "lift-A1"
        write(self.run / "run.json", dict(task="lift", stage="bc", seed=43, device="cuda",
              arguments={"data": "/private/data"},
              training={"chunk": {"command_conditioning": "full"}, "bc": {"split_seed": 42}}))
        write(self.run / "validation-005.json", report())
        (self.run / "metrics.jsonl").write_text('{"epoch":5,"train_l1":0.0}' + "\n")
        write(self.run / "best_pickup.json", {"epoch": 5})
        write(self.run / "development-pickup.json", report(checkpoint="best_pickup.pt"))
        self.jobs = self.study / "lift-original"
        write(self.jobs / "execution-5.json", report())
        write(self.jobs / "handoff-grasp.json", report(handoff="grasp", autonomous=False))
        write(self.jobs / "traces" / "hidden" / "execution-1.json", report())
        write(self.study / "preflight" / "lift.json", dict(initial=.4, final=.05, passed=True))

    def test_discovery_separates_handoffs_and_deduplicates_roots(self):
        data = portable(load_progress([self.run / "development-pickup.json", self.run, self.study,
                                      self.study, self.run / "validation-005.json"]))
        self.assertEqual(len(data["runs"]), 1)
        self.assertEqual(data["runs"][0]["selected_epochs"], {"pickup": 5})
        self.assertCountEqual([row["group"] for row in data["evaluations"]],
                              ["validation", "pickup_development", "execution", "handoff-grasp"])
        self.assertTrue(data["checks"][0]["passed"])
        self.assertEqual(data["evaluations"][0]["step"], 5)
        self.assertTrue(data["evaluations"][0]["verified"])
        self.assertEqual(data["evaluations"][0]["episodes"][0]["seed"], "9007199254740993")
        self.assertNotIn("private", json.dumps(data))
        direct = portable(load_progress([self.jobs / "execution-5.json"]))
        self.assertEqual(direct["evaluations"][0]["execution"]["execute"], 5)
        self.assertFalse(direct["runs"])

    def test_export_is_offline_and_contains_only_public_tables(self):
        write(self.jobs / "cpu.json", dict(physics=False, episodes=[
            {"seed": 1, "steps": 2, "first_difference": {"issued": 0}, "max_abs": {"issued": .1}}]))
        write(self.jobs / "offline.json", {"task": "lift", "train": {}, "validation": {
            "groups": {"all": {"1": {"limited_mae": [0., 1., 2., 3., 4., 5.]}}},
            "swap_l1": {"phase/hold": {"original": 0., "wrist": .2}}}})
        write(self.study / "lift-development-comparison.json", dict(task="lift", episodes=100, runs=[
            {"path": "/private/runs/A1/development.json", "pickup_paired": {"gains": 5, "losses": 3, "difference_pp": 2.}}]))
        (self.jobs / "best.pt").write_bytes(b"private weights")
        write(self.jobs / "execution-5.job.json", {"command": ["/private/credentials"]})
        write(self.study / "=formula" / "execution-1.json", report())
        output = self.root / "out" / "results.zip"
        page = self.root / "dashboard.html"
        with patch("builtins.print"):
            main([str(self.study), "--export", str(output), "--output", str(page)])
        with ZipFile(output) as bundle:
            self.assertIsNone(bundle.testzip())
            self.assertEqual(bundle.read("dashboard.html"), page.read_bytes())
            self.assertIn(b'data-mode="snapshot"', bundle.read("dashboard.html"))
            self.assertEqual(set(bundle.namelist()), {"README.txt", "dashboard.html", "results.json",
                "runs.csv", "metrics.csv", "summary.csv", "episodes.csv", "offline.csv", "checks.csv",
                "replays.csv", "paired.csv", "swaps.csv"})
            for name in bundle.namelist():
                self.assertNotIn(b"/private/", bundle.read(name))
                self.assertNotIn(b"private-config", bundle.read(name))

            def rows(name):
                return list(csv.DictReader(StringIO(bundle.read(name + ".csv").decode("utf-8-sig"))))
            self.assertEqual(len(rows("summary")), len(json.loads(bundle.read("results.json"))["evaluations"]))
            self.assertEqual(rows("metrics")[0]["train_l1"], "0.0")
            self.assertEqual(rows("episodes")[0]["pickup_by_300"], "False")
            self.assertEqual(rows("offline")[0]["limited_mae_gripper"], "5.0")
            self.assertEqual(rows("paired")[0]["difference_pp"], "2.0")
            self.assertIn("'=formula", [row["name"] for row in rows("summary")])

    def test_live_discovery_preserves_ids_and_ignores_partial_reports(self):
        first = load_progress([self.study])
        write(self.study / "aaa" / "run.json", {"task": "stack"})
        (self.jobs / "diagnose.json").write_text('{"total":')
        second = load_progress([self.study])
        self.assertEqual(first["runs"][0]["id"], second["runs"][1]["id"])
        self.assertIn("diagnose.json", second["warnings"][0])
        self.assertIn('data-mode="live"', render(second, live=True))
        self.assertIn("results.zip", render(second, live=True))

    def test_snapshot_reopens_without_raw_reports_or_duplicate_trials(self):
        output = self.root / "previous.zip"
        with patch("builtins.print"):
            main([str(self.study), "--export", str(output)])
        folder = self.root / "unpacked"
        with ZipFile(output) as bundle:
            snapshot = json.loads(bundle.read("results.json"))
        write(folder / "results.json", snapshot)
        for inputs in ([output], [folder], [folder / "results.json"], [folder, output]):
            refreshed = portable(load_progress(inputs))
            self.assertEqual(dict(refreshed, as_of=snapshot["as_of"]), snapshot)
        with ZipFile(self.root / "wrong.zip", "w") as archive:
            archive.writestr("dashboard.html", "ignored")
        self.assertIn("results.json", load_progress([self.root / "wrong.zip"])["warnings"][0])

    def test_script_free_preview_includes_rates_and_training_history(self):
        write(self.run / "development.json", report(total=20, pickup_rate_by_300=.25))
        with (self.run / "metrics.jsonl").open("a") as out:
            out.write('{"epoch":6,"train_l1":0.2,"validation_l1":0.3}\n')
        data = load_progress([self.study])
        data["runs"][0]["name"] = "run </script><test>"
        preview = render(data).split('<div id="preview">')[1].split('<div id="interactive"')[0]
        for fragment in ("25%", "0%", "run &lt;/script&gt;&lt;test&gt;", "<polyline", "0.3", "Epoch 6"):
            self.assertIn(fragment, preview)
        self.assertNotIn("<test>", preview)

    def test_viewer_keeps_assets_but_reads_new_metrics_after_checkout_update(self):
        first = render(load_progress([self.run]), live=True)
        with (self.run / "metrics.jsonl").open("a") as out:
            out.write('{"epoch":6,"train_l1":0.0356,"validation_l1":0.0832,"real_validation_l1":0.1459}\n')
        data = load_progress([self.run])
        with patch.object(Path, "read_text", side_effect=AssertionError("reloaded assets from disk")):
            for live in (True, False):
                page = render(data, live=live)
                self.assertIn("Epoch 6", page)
                self.assertIn("Real validation L1", page)
                self.assertNotIn("DASHBOARD_PREVIEW", page)
                self.assertNotIn("<!-- STUDY_PREVIEW -->", page)
        self.assertNotIn("Epoch 6", first)

    def test_curriculum_and_masked_loss_in_study_export(self):
        write(self.run / "dataset.json", dict(
            episodes=[dict(split="train", used_steps=200), dict(split="train", used_steps=150)],
            demonstrations=dict(variant="D4", clean_train=1, warmup_epochs=10)))
        (self.run / "metrics.jsonl").write_text(json.dumps(dict(
            epoch=11, sim_starts=350, clean_starts=263, recovery_starts=87, train_objective=.125)))
        study = portable(load_progress([self.run]))
        record, = study["runs"]
        self.assertEqual(record["dataset"], dict(train=2, demo_variant="D4", clean_train=1, warmup_epochs=10))
        latest, = record["metrics"]
        self.assertEqual([latest[k] for k in ("clean_starts", "recovery_starts", "train_objective")], [263,87,.125])

    def check_browser(self, html, check, before=""):
        page = self.root / "dashboard.html"
        page.write_text(html.replace("<body>", f"<body><script>{before}</script>")
                        .replace("</body>", f"<script>{check}</script></body>"))
        result = subprocess.run([os.environ["SO101_TEST_CHROME"], "--headless", "--disable-gpu",
                                 "--disable-background-networking", "--no-first-run",
                                 f"--user-data-dir={self.root}/browser", "--dump-dom", page.as_uri()],
                                capture_output=True, check=True, timeout=40)
        body = result.stdout.split(b"<body", 1)[-1]
        self.assertTrue(body.startswith(b' data-tested="passed"'), body[:300])

    @unittest.skipUnless(os.environ.get("SO101_TEST_CHROME"), "set SO101_TEST_CHROME for browser rendering")
    def test_headless_dashboard(self):
        self.check_browser(render(load_progress([self.study])),
                           Path(__file__).with_name("dashboard_smoke.js").read_text(),
                           "window.ResizeObserver = undefined;")

    @unittest.skipUnless(os.environ.get("SO101_TEST_CHROME"), "set SO101_TEST_CHROME for browser rendering")
    def test_stack_placement_recovery_in_results_and_training(self):
        run = self.study / "stack-D2"
        write(run / "run.json", dict(task="stack", stage="bc"))
        (run / "metrics.jsonl").write_text('{"epoch":5,"train_l1":0.1}\n')
        result = dict(task="stack", total=3, successes=1, off_center_episodes=2, off_center_releases=1,
                      successes_after_off_center=1, success_given_off_center=.5, relaxed_stack_rate=2/3,
                      episodes=[dict(seed=i, reason="success" if i == 0 else "timeout",
                                     relaxed_stack=i < 2, off_center_support=i < 2, off_center_release=i == 1) for i in range(3)])
        write(run / "development.json", result)
        write(run / "validation-005.json", result)
        data = load_progress([run])
        for record in portable(data)["evaluations"]:
            self.assertEqual(record["success_given_off_center"], .5)
            self.assertTrue(record["episodes"][1]["off_center_release"])
            self.assertTrue(record["episodes"][1]["relaxed_stack"])
            self.assertEqual(record["relaxed_stack_rate"], 2/3)
        self.check_browser(render(data), """
            const results = document.querySelector("#results").textContent;
            if (!results.includes("Off-center placements") || !results.includes("1/2 · 50%") || !results.includes("Stable ≤10 mm"))
                throw Error("Missing Stack recovery table");
            Array.from(document.querySelectorAll("#pages button")).find(b => b.textContent === "Training").click();
            const inspection = document.querySelector("#inspection").textContent;
            if (!inspection.includes("Success among off-center trials") || !inspection.includes("1/2"))
                throw Error("Missing Stack recovery counts");
            document.body.dataset.tested = "passed";
        """)

    @unittest.skipUnless(os.environ.get("SO101_TEST_CHROME"), "set SO101_TEST_CHROME for browser rendering")
    def test_live_legacy_server_and_current_assets(self):
        # A pre-export server reads the current HTML and chart code on each GET.
        # It never injects results.js, a static preview or the flat evaluations table.
        data = load_progress([self.run])
        payload = {key: data[key] for key in ("runs", "as_of", "warnings")}
        html = ((ASSETS / "progress.html").read_text()
                .replace("/* DASHBOARD_CSS */", (ASSETS / "progress.css").read_text())
                .replace("/* DASHBOARD_JS */", (ASSETS / "progress.js").read_text())
                .replace("DASHBOARD_MODE", "live").replace("DASHBOARD_DATA", json.dumps(payload)))
        self.check_browser(html, """
            if (!document.getElementById("interactive").hidden && document.querySelector("#diagnostics canvas")
                && document.querySelector("#validation-chart canvas") && document.getElementById("zip").hidden
                && document.getElementById("warnings").textContent.includes("Restart only")
                && !document.body.innerText.includes("DASHBOARD_PREVIEW")) document.body.dataset.tested = "passed";
        """)

    @unittest.skipUnless(os.environ.get("SO101_TEST_CHROME"), "set SO101_TEST_CHROME for browser rendering")
    def test_live_refresh_from_preflight_to_mixed_training(self):
        study = self.root / "bc-mixed-v1"
        write(study / "preflight" / "lift.json", dict(initial=.4, final=.05, passed=True))
        html = render(load_progress([study]), live=True)
        run = study / "lift-M0-s42"
        write(run / "run.json", dict(task="lift", stage="bc", seed=42, device="cuda"))
        write(run / "validation-005.json", report(total=20, episodes=[], contact_rate=.8,
              grasp_rate=.3, pickup_rate_by_300=.1, height_success_rate_by_300=0.))
        (run / "metrics.jsonl").write_text(
            '{"epoch":6,"train_l1":0.0356,"validation_l1":0.0832,"real_validation_l1":0.1459,'
            '"real_starts":0,"sim_starts":9367,"optimizer_steps":296}\n')
        updated = portable(load_progress([study]))
        updated.pop("swaps")
        updated["offline"] = None
        self.check_browser(html, """
            (async () => {
              const active = () => document.querySelector('#pages [aria-pressed=true]').textContent;
              if (active() !== "Checks") throw Error("Missing preflight");
              await window.poll();
              const metrics = selector => Object.fromEntries([...document.querySelectorAll(selector)]
                .map(item => [item.firstChild.textContent, item.lastChild.textContent]));
              const values = metrics("#summary .epoch-metrics > div");
              const stages = metrics("#inspection .mini-grid > div");
              if (active() !== "Training" || document.getElementById("interactive").hidden
                  || !document.querySelector("#diagnostics canvas") || !document.querySelector("#validation-chart canvas")
                  || values["Real starts"] !== "0" || values["Real validation L1"] !== "0.1459"
                  || values["Sim validation L1"] !== "0.0832") throw Error("Missing epoch metrics");
              if (stages["Pickup by 300"] !== "10%" || stages["5 cm crossing"] !== "0%"
                  || document.querySelector("#inspection .outcome-bar")) throw Error("Incorrect aggregate results");
              document.body.dataset.tested = "passed";
            })().catch(error => document.body.dataset.tested = error.message);
        """, "const nextStudy = " + json.dumps(updated) + """\n
            window.setTimeout = (fn, delay) => { if (delay === 5000) window.poll = fn; };
            window.fetch = async path => ({ok: path === "/data.json", json: async () => nextStudy});
        """)
