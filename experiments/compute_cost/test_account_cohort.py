"""Tests of account_cohort.py on a small synthetic cohort (in process, no network, no scheduler:
the accounting dumps, the traces, the job tables and the checkpoint files are written by the test).

Run: python -m pytest -p no:cacheprovider experiments/compute_cost/test_account_cohort.py

The cohort has two runs. slide-A holds seven completed tasks of a Nextflow session (and one
preempted attempt), slide-B two. The niche step of slide-A is given either as a job table (an
array job of two layer tasks, one of them preempted twice and resumed from a checkpoint, and a
pairwise job) or as three tasks of the session. CPU hours are reserved cores times elapsed time:

    slide-A session   readZarr 0.1, noneNorm 0.2, hvg_selection 1.0, annotation 0.2 (HVG, highly
                      variable gene, fraction 0.75) and 0.3 (fraction 1.0), hvg_benchmark 8.0,
                      generate_report 1/60
    niche job table   layer none 4.0; layer cpm 1.0 (first attempt, up to its checkpoint) + 0
                      (second attempt, no checkpoint) + 0.5 (completing attempt); pairwise 0.01
"""

import csv
import os
from datetime import datetime, timedelta

import pytest

import account_cohort as ac

ALLOC = ("JobID|JobName|State|ExitCode|Elapsed|ElapsedRaw|AllocCPUS|ReqCPUS|ReqMem|Timelimit|Submit|Start|End|"
         "WorkDir|NodeList|Partition|CPUTimeRAW|NNodes|QOS|Restarts").split("|")
STEPS = ("JobID|JobName|State|ExitCode|Elapsed|ElapsedRaw|AllocCPUS|ReqMem|MaxRSS|MaxVMSize|AveRSS|TotalCPU|"
         "UserCPU|SystemCPU|CPUTimeRAW|NodeList|Start|End").split("|")
T0 = datetime(2026, 1, 5, 8, 0, 0)
STAMP = "20260105_080000"
SESSION_A = 0.1 + 0.2 + 1.0 + 0.2 + 0.3 + 8.0 + 1 / 60
LIGHT_A = 0.1 + 0.2 + 1.0 + 0.2 + 1 / 60
NICHE_TABLE = 4.0 + 1.0 + 0.5 + 0.01


def at(seconds):
    return (T0 + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S")


def stamp(path, seconds):
    """Give a file the modification time T0 + seconds."""
    t = (T0 + timedelta(seconds=seconds)).timestamp()
    os.utime(path, (t, t))


class Cohort:
    """Writes the inputs of account_cohort.py under one folder and runs it."""

    def __init__(self, root):
        self.root = str(root)
        self.alloc, self.steps = [], []
        for d in ("sacct", "logs", "cohort", "niches"):
            os.makedirs(os.path.join(self.root, d))

    def job(self, jobid, name, start, seconds, cpus, state="COMPLETED", workdir="", mem="4G", restarts=0):
        self.alloc.append(dict(zip(ALLOC, [
            jobid, name, state, "0:0", "", str(seconds), str(cpus), str(cpus), mem, "1:00:00", at(start), at(start),
            at(start + seconds), workdir, "node1", "cpu", str(cpus * seconds), "1", "normal", str(restarts)])))
        self.steps.append(dict(zip(STEPS, [
            jobid + ".batch", "batch", state, "0:0", "", str(seconds), str(cpus), "", "1048576K", "", "",
            "00:01:00", "", "", str(cpus * seconds), "node1", at(start), at(start + seconds)])))

    def workdir(self, run, name, fraction=None):
        path = os.path.join(self.root, "cohort_work", run, "ab", name)
        os.makedirs(path)
        if fraction:
            open(os.path.join(path, f"top_{fraction}_selected_hvg_per_method.csv"), "w").close()
        return path

    def session(self, run, driver, tasks):
        """A run: its driver job, its report and the trace of its session; tasks are (job id, name, start,
        seconds, cores, state, HVG fraction), the completed ones listed in the trace."""
        self.job(driver, f"nf_{run}", 0, 20000, 1)
        os.makedirs(os.path.join(self.root, "cohort", run))
        open(os.path.join(self.root, "cohort", run, "BISTRO_report.html"), "w").close()
        os.makedirs(os.path.join(self.root, "logs", run))
        rows = []
        for jobid, name, start, seconds, cpus, state, fraction in tasks:
            wd = self.workdir(run, f"cd{jobid}", fraction)
            self.job(jobid, name, start, seconds, cpus, state=state, workdir=wd)
            if state == "COMPLETED":
                rows.append({"native_id": jobid, "status": "COMPLETED", "workdir": wd})
        with open(os.path.join(self.root, "logs", run, f"trace_{driver}.txt"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["native_id", "status", "workdir"], delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    def niche_table(self):
        """The job table of the niche step of slide-A with its layer listing, checkpoints and label files."""
        out = os.path.join(self.root, "niches")
        os.makedirs(os.path.join(out, "slide-A", "jobs"))
        with open(os.path.join(out, "slide-A", "jobs", f"layers_{STAMP}.txt"), "w") as fh:
            fh.write("none\ncpm\n")
        header = "submitted\tjob_id\tname\trun\tkind\tn_tasks\tcpus\tmem\ttime\troot\tbistro_commit\tscript\tpurpose\n"
        rows = [(STAMP, "200", "niches_slide-A", "slide-A", "layers", "2", "8"),
                (STAMP, "201", "niches_ari_slide-A", "slide-A", "pairwise", "1", "1"),
                (STAMP, "202", "niches_figure", "all", "figure", "1", "1")]
        with open(os.path.join(out, "jobs.tsv"), "w") as fh:
            fh.write(header + "".join("\t".join(r + ("8G", "01:00:00", "", "abc1234", "", "")) + "\n" for r in rows))
        self.job("200_0", "niches_slide-A", 1000, 1800, 8)
        self.job("200_1", "niches_slide-A", 1000, 900, 8, state="PREEMPTED")
        self.job("200_1", "niches_slide-A", 2000, 300, 8, state="PREEMPTED", restarts=1)
        self.job("200_1", "niches_slide-A", 2400, 225, 8, restarts=2)
        self.job("201", "niches_ari_slide-A", 2900, 36, 1)
        self.job("202", "niches_figure", 3000, 500, 1)             # a row of another kind: not a task of a run
        self.job("999_0", "niches_slide-A", 500, 400, 8)           # a job the table does not list
        ckpt = os.path.join(out, "slide-A", "checkpoints", "cpm")
        os.makedirs(ckpt)
        for name, seconds in (("partition_a.json", 1300), ("partition_b.json", 1450), ("params.json", 2620)):
            open(os.path.join(ckpt, name), "w").close()
            stamp(os.path.join(ckpt, name), seconds)
        labels = os.path.join(out, "slide-A", "toy_niche_labels_cpm_lambda0.2_res0.5.csv")
        open(labels, "w").close()
        stamp(labels, 2600)
        return os.path.join(out, "jobs.tsv")

    def run(self, name, *options):
        for stem, cols, rows in (("alloc", ALLOC, self.alloc), ("steps", STEPS, self.steps)):
            with open(os.path.join(self.root, "sacct", f"{stem}_a.psv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, delimiter="|")
                w.writeheader()
                w.writerows(rows)
        with open(os.path.join(self.root, "logs", "submitted.tsv"), "w") as fh:
            fh.write("run\tconfig\tdriver_jobid\nslide-A\tslide-a\t100\nslide-B\tslide-b\t300\n")
        with open(os.path.join(self.root, "datasets.csv"), "w") as fh:
            fh.write("run,technology,fov_source,n_cells_after_qc,n_genes,n_fovs\n"
                     "slide-A,CosMx,vendor,50000,1000,20\nslide-B,Xenium,grid,20000,300,10\n")
        out = os.path.join(self.root, name)
        ac.main(["--sacct", os.path.join(self.root, "sacct"), "--cohort-logs", os.path.join(self.root, "logs"),
                 "--cohort", os.path.join(self.root, "cohort"), "--datasets", os.path.join(self.root, "datasets.csv"),
                 "--out", out, *options])
        return out


SESSION_TASKS_A = [("101", "nf-readZarr", 10, 180, 2, "COMPLETED", None),
                   ("102", "nf-noneNorm", 200, 360, 2, "COMPLETED", None),
                   ("103", "nf-hvg_selection_(1)", 600, 100, 4, "PREEMPTED", None),
                   ("104", "nf-hvg_selection_(1)", 700, 900, 4, "COMPLETED", None),
                   ("105", "nf-insitutype_annotation_(1)", 1700, 720, 1, "COMPLETED", "0.75"),
                   ("106", "nf-insitutype_annotation_(2)", 1700, 1080, 1, "COMPLETED", "1.0"),
                   ("107", "nf-hvg_benchmark_(1)", 3000, 7200, 4, "COMPLETED", None),
                   ("108", "nf-generate_report", 11000, 60, 1, "COMPLETED", None)]
SESSION_TASKS_B = [("301", "nf-readZarr", 10, 360, 2, "COMPLETED", None),
                   ("302", "nf-hvg_benchmark_(1)", 500, 3600, 2, "COMPLETED", None)]
NICHE_SESSION_TASKS = [("110", "nf-niche_identification_(1)", 1700, 900, 4, "COMPLETED", None),
                       ("111", "nf-niche_identification_(2)", 1700, 1800, 4, "COMPLETED", None),
                       ("112", "nf-niche_pairwise_ari", 3600, 36, 1, "COMPLETED", None)]


def table(folder, name):
    with open(os.path.join(folder, name), newline="") as fh:
        return list(csv.DictReader(fh))


def one(rows, **where):
    hits = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(hits) == 1, (where, len(hits))
    return hits[0]


@pytest.fixture
def cohort(tmp_path):
    c = Cohort(tmp_path)
    c.session("slide-A", "100", SESSION_TASKS_A)
    c.session("slide-B", "300", SESSION_TASKS_B)
    return c


def test_session_tasks_alone(cohort):
    out = cohort.run("plain")
    a = one(table(out, "per_run.csv"), run="slide-A")
    assert int(a["n_tasks_completed"]) == 7 and int(a["n_attempts_total"]) == 8 and int(a["n_preempted"]) == 1
    assert float(a["alloc_cpu_h_completed"]) == pytest.approx(SESSION_A)
    light = one(table(out, "lightweight.csv"), run="slide-A")
    assert float(light["light_alloc_cpu_h"]) == pytest.approx(LIGHT_A)
    assert int(light["light_tasks_at_threshold"]) == 1
    assert not os.path.exists(os.path.join(out, "niche_step.csv"))


def test_niche_job_table_is_counted_into_the_run(cohort):
    out = cohort.run("niche", "--niche-jobs", cohort.niche_table())
    a = one(table(out, "per_run.csv"), run="slide-A")
    assert int(a["n_tasks_completed"]) == 7 + 3
    assert int(a["n_attempts_total"]) == 8 + 5 and int(a["n_preempted"]) == 1 + 2
    assert float(a["alloc_cpu_h_completed"]) == pytest.approx(SESSION_A + NICHE_TABLE)
    steps = table(out, "per_run_process.csv")
    layers = one(steps, run="slide-A", process="niche_identification")
    assert int(layers["n_completed"]) == 2 and int(layers["n_attempts"]) == 4 and int(layers["n_preempted"]) == 2
    assert layers["alloc_cpus"] == "8"
    assert float(layers["alloc_cpu_h_completed"]) == pytest.approx(5.5)
    assert float(layers["alloc_cpu_h_all"]) == pytest.approx(8 * (1800 + 900 + 300 + 225) / 3600)
    assert float(layers["share_alloc_completed"]) == pytest.approx(5.5 / (SESSION_A + NICHE_TABLE))
    pairwise = one(steps, run="slide-A", process="niche_pairwise_ari")
    assert int(pairwise["n_completed"]) == 1 and float(pairwise["alloc_cpu_h_completed"]) == pytest.approx(0.01)
    # the two processes stand after the HVG overlap plot and before the annotation, as in the workflow
    order = [r["process"] for r in steps if r["run"] == "slide-A"]
    assert order.index("hvg_selection") < order.index("niche_identification") < order.index("niche_pairwise_ari") \
        < order.index("insitutype_annotation")


def test_preempted_niche_task_counts_up_to_its_last_checkpoint(cohort):
    out = cohort.run("niche", "--niche-jobs", cohort.niche_table())
    attempts = [r for r in table(out, "jobs.csv") if r["jobid"] == "200_1"]
    assert [(r["state"], r["kept_s"], r["completed"]) for r in attempts] == [
        ("PREEMPTED", "450", "True"), ("PREEMPTED", "0", "False"), ("COMPLETED", "225", "True")]
    kept = [r for r in table(out, "tasks.csv") if r["process"] in ac.NICHE]
    assert sorted(r["jobid"] for r in kept) == ["200_0", "200_1", "200_1", "201"]


def test_rows_of_another_kind_and_unlisted_jobs_are_not_tasks(cohort):
    out = cohort.run("niche", "--niche-jobs", cohort.niche_table())
    ids = {r["jobid"] for r in table(out, "jobs.csv")}
    assert "202" not in ids and "999_0" not in ids


def test_other_steps_and_runs_are_unchanged_by_the_niche_table(cohort):
    plain = cohort.run("plain")
    niche = cohort.run("niche", "--niche-jobs", cohort.niche_table())
    shares = {"share_alloc_completed", "share_used_completed"}
    before = table(plain, "per_run_process.csv")
    after = [r for r in table(niche, "per_run_process.csv") if r["process"] not in ac.NICHE]
    assert len(before) == len(after)
    for b, a in zip(before, after):
        differing = {k for k in b if b[k] != a[k]}
        assert differing <= (shares if b["run"] == "slide-A" else set())
    assert one(table(plain, "per_run.csv"), run="slide-B") == one(table(niche, "per_run.csv"), run="slide-B")
    assert table(plain, "drivers.csv") == table(niche, "drivers.csv")
    jobs_before, jobs_after = table(plain, "jobs.csv"), table(niche, "jobs.csv")
    assert jobs_after[:len(jobs_before)] == jobs_before
    assert {r["process"] for r in jobs_after[len(jobs_before):]} == set(ac.NICHE)


def test_lightweight_sum_leaves_out_niche_tasks_of_a_job_table(cohort):
    plain = one(table(cohort.run("plain"), "lightweight.csv"), run="slide-A")
    niche = one(table(cohort.run("niche", "--niche-jobs", cohort.niche_table()), "lightweight.csv"), run="slide-A")
    for column in ("light_alloc_cpu_h", "light_used_cpu_h", "light_alloc_cpu_h_one_fifth", "light_tasks_at_threshold",
                   "light_longest_task_h", "light_peak_rss_gb", "hvg_benchmark_alloc_cpu_h"):
        assert plain[column] == niche[column]
    assert float(niche["light_alloc_cpu_h"]) == pytest.approx(LIGHT_A)
    assert float(niche["full_alloc_cpu_h"]) == pytest.approx(SESSION_A + NICHE_TABLE)
    assert float(niche["light_share_of_full"]) == pytest.approx(LIGHT_A / (SESSION_A + NICHE_TABLE))


def test_lightweight_sum_leaves_out_niche_tasks_of_the_session(tmp_path):
    c = Cohort(tmp_path)
    c.session("slide-A", "100", SESSION_TASKS_A + NICHE_SESSION_TASKS)
    c.session("slide-B", "300", SESSION_TASKS_B)
    out = c.run("session")
    niche_cost = 4 * 900 / 3600 + 4 * 1800 / 3600 + 36 / 3600
    a = one(table(out, "per_run.csv"), run="slide-A")
    assert int(a["n_tasks_completed"]) == 7 + 3
    assert float(a["alloc_cpu_h_completed"]) == pytest.approx(SESSION_A + niche_cost)
    light = one(table(out, "lightweight.csv"), run="slide-A")
    assert float(light["light_alloc_cpu_h"]) == pytest.approx(LIGHT_A)
    assert float(light["light_longest_task_h"]) == pytest.approx(900 / 3600)        # hvg_selection, not a niche task
    step = one(table(out, "niche_step.csv"), run="slide-A")
    assert int(step["n_tasks_completed"]) == 3 and step["alloc_cpus_niche_identification"] == "4"
    assert float(step["alloc_cpu_h_completed"]) == pytest.approx(niche_cost)


def test_niche_step_table(cohort):
    out = cohort.run("niche", "--niche-jobs", cohort.niche_table())
    rows = table(out, "niche_step.csv")
    assert [r["run"] for r in rows] == ["slide-A"]                                   # slide-B holds no niche task
    step = rows[0]
    assert int(step["n_tasks_completed"]) == 3 and int(step["n_attempts"]) == 5 and int(step["n_preempted"]) == 2
    assert step["alloc_cpus_niche_identification"] == "8" and step["alloc_cpus_niche_pairwise_ari"] == "1"
    assert float(step["alloc_cpu_h_completed"]) == pytest.approx(NICHE_TABLE)
    assert float(step["share_alloc_completed"]) == pytest.approx(NICHE_TABLE / (SESSION_A + NICHE_TABLE))
    assert float(step["longest_task_h"]) == pytest.approx(1800 / 3600)
    assert float(step["task_wall_sum_h_completed"]) == pytest.approx((1800 + 450 + 225 + 36) / 3600)
    assert step["first_start"] == at(1000) and step["last_end"] == at(2936)
    assert float(step["elapsed_h"]) == pytest.approx(1936 / 3600)


def test_attempt_listed_in_two_dumps_is_read_once(cohort):
    table_path = cohort.niche_table()
    first = cohort.run("niche", "--niche-jobs", table_path)
    again = [r for r in cohort.alloc if r["JobID"].startswith(("200", "201"))]
    with open(os.path.join(cohort.root, "sacct", "alloc_b.psv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[c for c in ALLOC if c != "WorkDir"], delimiter="|", extrasaction="ignore")
        w.writeheader()
        w.writerows(again)
    second = os.path.join(cohort.root, "twice")
    ac.main(["--sacct", os.path.join(cohort.root, "sacct"), "--cohort-logs", os.path.join(cohort.root, "logs"),
             "--cohort", os.path.join(cohort.root, "cohort"), "--datasets", os.path.join(cohort.root, "datasets.csv"),
             "--out", second, "--niche-jobs", table_path])
    for name in ("per_run.csv", "per_run_process.csv", "jobs.csv", "niche_step.csv"):
        assert table(first, name) == table(second, name)


def test_layer_listing_missing_counts_completed_attempts_only(cohort):
    table_path = cohort.niche_table()
    os.remove(os.path.join(cohort.root, "niches", "slide-A", "jobs", f"layers_{STAMP}.txt"))
    out = cohort.run("niche", "--niche-jobs", table_path)
    layers = one(table(out, "per_run_process.csv"), run="slide-A", process="niche_identification")
    assert int(layers["n_completed"]) == 2
    assert float(layers["alloc_cpu_h_completed"]) == pytest.approx(4.0 + 0.5)
    with open(os.path.join(out, "checks.txt")) as fh:
        assert f"layers_{STAMP}.txt" in fh.read()


def test_batch_effect_job_table_uses_the_same_rule(cohort):
    with open(os.path.join(cohort.root, "stage_jobs.tsv"), "w") as fh:
        fh.write("job_id\ttask\tlabel\n400\t0\tslide-A\n")
    cohort.job("400_0", "stage", 5000, 600, 2, state="PREEMPTED")
    cohort.job("400_0", "stage", 6000, 1200, 2, restarts=1)
    ckpt = os.path.join(cohort.root, "stage_out", "slide-A", "checkpoints")
    os.makedirs(ckpt)
    for name, seconds in (("toy_none_summary.csv", 5300), ("toy_cpm_summary.csv", 7000)):
        open(os.path.join(ckpt, name), "w").close()
        stamp(os.path.join(ckpt, name), seconds)
    out = cohort.run("stage", "--stage-jobs", os.path.join(cohort.root, "stage_jobs.tsv"), "--stage-out",
                     os.path.join(cohort.root, "stage_out"), "--stage-since", at(0), "--stage-name", "stage")
    step = one(table(out, "per_run_process.csv"), run="slide-A", process="batch_effect_evaluation")
    assert int(step["n_completed"]) == 1 and int(step["n_attempts"]) == 2
    assert float(step["alloc_cpu_h_completed"]) == pytest.approx(2 * (300 + 1200) / 3600)
    a = one(table(out, "per_run.csv"), run="slide-A")
    assert int(a["n_tasks_completed"]) == 7 + 1
    light = one(table(out, "lightweight.csv"), run="slide-A")
    assert float(light["light_alloc_cpu_h"]) == pytest.approx(LIGHT_A + 2 * (300 + 1200) / 3600)


def test_stage_job_table_needs_its_three_options(cohort):
    with pytest.raises(SystemExit):
        cohort.run("stage", "--stage-jobs", os.path.join(cohort.root, "stage_jobs.tsv"))


def test_credit_legs_counts_nothing_after_the_completing_leg():
    def leg(start, seconds, state):
        return {"attempt_kind": "final", "start": at(start), "end": at(start + seconds), "state": state,
                "elapsed_s": seconds, "kept_s": 0, "completed": False}
    legs = [leg(0, 100, "PREEMPTED"), leg(200, 50, "COMPLETED"), leg(400, 10, "COMPLETED")]
    checkpoints = [(T0 + timedelta(seconds=s)).timestamp() for s in (60, 230, 405)]
    assert ac.credit_legs(legs, checkpoints) is True
    assert [(l["kept_s"], l["completed"]) for l in legs] == [(60, True), (50, True), (0, False)]
    assert ac.credit_legs([leg(0, 100, "PREEMPTED")], []) is False
