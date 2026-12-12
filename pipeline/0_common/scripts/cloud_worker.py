"""On the uni GPU server: run the jobs that arrive in the Sciebo cloud folder, one after another.

Every 30 seconds it looks into the cloud folder inpainting-jobs/. A new job (<job>.zip with status
"queued") is downloaded and run on a free GPU (almost no memory in use, so not one someone else is
using); with several free GPUs, several jobs run at the same time, one per GPU. While a job runs, its
last progress line is written to <job>.status, and the finished model(s) are uploaded as
<job>__<file>.glb.
Only our own scripts run, with checked settings: run_job.py for inpainting jobs from Blender,
generate.py (one picture) or multi_image.py (several) for picture -> model jobs.
An "organise" job lets the local vision AI sort pictures (organise_pictures.py) and sends back its
answers and cut-outs as one .zip.
A "ping_<time>" job (Blender's "Test connection") runs nothing: it is answered at once, even when all
GPUs are busy, with the worker's code version and the GPUs' memory.

A job can ask for the newest code of a branch ("code": "main" in its job.json, from cloud.py --code):
the worker then brings this checkout to that branch's newest commit from the project's public GitHub
repository (fast-forward only; code never comes from the cloud folder), and restarts itself first if
its own file changed. So new code can be tested on the server without logging in there.

Usage (TRELLIS.2 environment, on the server, after python3 pipeline/0_common/scripts/cloud.py setup there):
    source activate.sh
    nohup python -u pipeline/0_common/scripts/cloud_worker.py > playground/outputs/cloud_worker.log 2>&1 &     # keeps running
    tail -f playground/outputs/cloud_worker.log                                               # watch it
    python pipeline/0_common/scripts/cloud_worker.py --once                                          # one round only
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import zipfile

import cloud
from cloud import PROJECT_DIR, Cloud

WORK = os.path.join(PROJECT_DIR, "playground", "outputs", "cloud_jobs")
CODE_URL = "https://github.com/SAMY-HASHEM/BP_3D-Modell-Inpainting.git"  # public: no login needed
FREE_MIB = 2000  # a GPU with less memory in use than this is free
# the settings a picture -> model job may use, with their checks, and which script knows them
CHECKS = {
    "resolution": lambda v: str(v) if str(v) in ("512", "1024", "1536", "2048") else None,
    "steps": lambda v: int(v) if 1 <= int(v) <= 100 else None,
    "seed": lambda v: int(v),
    "guidance": lambda v: float(v) if 0 <= float(v) <= 20 else None,
    "texture_guidance": lambda v: float(v) if 0 <= float(v) <= 20 else None,
    "max_tokens": lambda v: int(v) if 1000 <= int(v) <= 200000 else None,
    "faces": lambda v: int(v) if 10_000 <= int(v) <= 8_000_000 else None,
    "mirror": lambda v: bool(v),
    "mode": lambda v: v if v in ("multidiffusion", "stochastic") else None,
}
KNOWS = {
    "pipeline/1_model_generation/1.4_shape/scripts/generate.py": {"resolution", "steps", "seed", "guidance", "texture_guidance", "max_tokens", "faces"},
    "pipeline/1_model_generation/1.4_shape/scripts/multi_image.py": {"resolution", "steps", "seed", "guidance", "max_tokens", "faces", "mirror", "mode"},
}


def command_for(job, folder, zip_path, gpu):
    """The command that runs this job, built only from checked values."""
    if job.get("kind", "inpaint") == "inpaint":
        return [sys.executable, "-u", "pipeline/0_common/scripts/run_job.py", zip_path, "--gpu", str(gpu)]
    if job["kind"] == "organise":
        folders = []
        for name in job["objects"]:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
                raise ValueError(f"not an object name: {name}")
            folders.append(os.path.join(folder, "objects", name))
            if not os.path.isdir(folders[-1]):
                raise ValueError(f"object missing in the job: {name}")
        return [sys.executable, "-u", "pipeline/1_model_generation/1.1_views/scripts/organise_pictures.py", *folders,
                "--out", os.path.join(folder, "organised"), "--zip"]
    if job["kind"] == "pipeline":  # the whole grid loop for one character (pipeline/5_front_ends/scripts/auto_pipeline.py)
        name = job.get("name", "")
        rounds, threshold = int(job.get("rounds", 3)), float(job.get("threshold", 85))
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) or not 0 <= rounds <= 5 or not 50 <= threshold <= 100:
            raise ValueError(f"bad pipeline job: {name}, {rounds} rounds, threshold {threshold}")
        pictures = os.path.join(folder, "pictures")
        if not os.path.isdir(pictures) or not os.listdir(pictures):
            raise ValueError("no pictures in the job")
        if job.get("loop") == "correct":  # the correction loop (pipeline/1_model_generation/1.4_shape/scripts/correct.py) instead of the grid loop
            sides = job.get("sides", "")
            if not re.fullmatch(r"[a-z, -]{0,80}", sides) or job.get("base_from", "best") not in ("best", "one", "all"):
                raise ValueError(f"bad correction job: sides {sides!r}, base from {job.get('base_from')!r}")
            return [sys.executable, "-u", "pipeline/1_model_generation/1.4_shape/scripts/correct.py", pictures, "--name", name,
                    "--out", os.path.join(folder, name), "--rounds", str(rounds), "--threshold", str(threshold),
                    "--base-from", job.get("base_from", "best"), "--zip",
                    "--live", os.path.basename(os.path.normpath(folder))] + (["--sides", sides] if sides else [])
        return [sys.executable, "-u", "pipeline/5_front_ends/scripts/auto_pipeline.py", pictures, "--name", name,
                "--out", os.path.join(folder, name), "--rounds", str(rounds), "--threshold", str(threshold), "--zip",
                "--live", os.path.basename(os.path.normpath(folder))]
    if job["kind"] == "check":  # what this server has for the pipeline (pipeline/0_common/scripts/server_check.py)
        return [sys.executable, "-u", "pipeline/0_common/scripts/server_check.py", "--out", folder]
    if job["kind"] == "flow":  # a whole flow, every node here: for a computer without a GPU (pipeline/5_front_ends/scripts/run_flow.py)
        return [sys.executable, "-u", "pipeline/5_front_ends/scripts/run_flow.py", folder, "--live", os.path.basename(os.path.normpath(folder))]
    if job["kind"] != "generate":
        raise ValueError(f"unknown kind of job: {job['kind']}")
    pictures = [os.path.join(folder, os.path.basename(p)) for p in job["pictures"]]
    shapes = [os.path.join(folder, os.path.basename(p)) for p in job.get("shape_only", [])]
    for p in pictures + shapes:
        if not os.path.isfile(p):
            raise ValueError(f"picture missing in the job: {os.path.basename(p)}")
    script = "pipeline/1_model_generation/1.4_shape/scripts/generate.py" if len(pictures) + len(shapes) == 1 else "pipeline/1_model_generation/1.4_shape/scripts/multi_image.py"
    command = [sys.executable, "-u", script, *pictures] + (["--shape-only", *shapes] if shapes else [])
    for key, value in job.get("options", {}).items():
        if key not in CHECKS:
            raise ValueError(f"unknown setting: {key}")
        value = CHECKS[key](value)  # every value is checked, also ones this script won't use
        if value is None:
            raise ValueError(f"setting out of range: {key}={job['options'][key]}")
        if key not in KNOWS[script]:
            continue  # e.g. --mirror with one picture: generate.py doesn't have it
        flag = "--" + key.replace("_", "-")
        command += [flag] if value is True else [] if value is False else [flag, str(value)]
    return command


def use_code(branch, project=PROJECT_DIR):
    """Brings the checkout to the newest commit of `branch` on GitHub (fast-forward only). Returns that
    commit ("<hash> <subject>") and whether this worker's own file changed (then it must restart)."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,59}", branch) or ".." in branch:
        raise ValueError(f"not a branch name: {branch}")
    me = _paths.script("cloud_worker.py")
    before = open(me, "rb").read() if os.path.isfile(me) else None
    git = lambda *a: subprocess.run(["git", "-C", project, *a], check=True, capture_output=True, text=True,
                                    env=git_env()).stdout.strip()
    try:
        git("fetch", "-q", CODE_URL, f"+refs/heads/{branch}:refs/remotes/github/{branch}")
        if git("rev-parse", "--abbrev-ref", "HEAD") == branch:
            git("merge", "-q", "--ff-only", f"refs/remotes/github/{branch}")
        else:
            git("checkout", "-q", "-B", branch, f"refs/remotes/github/{branch}")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"couldn't get the code of {branch}: {e.stderr.strip()[-300:]}")
    after = open(me, "rb").read() if os.path.isfile(me) else None
    return git("log", "-1", "--format=%h %s"), after != before


def gpu_memory():
    """{GPU number: MiB of memory in use}, from nvidia-smi (empty without GPUs)."""
    try:
        lines = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        return {}
    return dict(tuple(int(x) for x in line.split(",")) for line in lines)


def git_env():
    """The environment for git: without the proxy once the cloud connection found it down."""
    if cloud.DIRECT is None:
        return None
    return {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy")}


def code_is_current(branch, project=PROJECT_DIR):
    """Whether the checkout already is on `branch` at its newest commit on GitHub: then a job asking for
    it needs no switch and can start next to the running ones."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,59}", branch) or ".." in branch:
        return False
    git = lambda *a: subprocess.run(["git", "-C", project, *a], check=True, capture_output=True, text=True,
                                    env=git_env()).stdout.strip()
    try:
        git("fetch", "-q", CODE_URL, f"+refs/heads/{branch}:refs/remotes/github/{branch}")
        return (git("rev-parse", "--abbrev-ref", "HEAD") == branch
                and git("rev-parse", "HEAD") == git("rev-parse", f"refs/remotes/github/{branch}"))
    except subprocess.CalledProcessError:
        return False


def prepare(cloud, job_name):
    """Downloads a queued job; returns its folder, zip and job.json."""
    folder = os.path.join(WORK, job_name)
    os.makedirs(folder, exist_ok=True)
    zip_path = os.path.join(folder, job_name + ".zip")
    if not os.path.isfile(zip_path):  # a job waiting for its turn is downloaded only once
        cloud.write_status(job_name, "running", "downloading the job")
        cloud.download(job_name + ".zip", zip_path + ".part")
        os.replace(zip_path + ".part", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        job = json.loads(z.read("job.json"))
        if job.get("kind") in ("generate", "organise", "pipeline", "flow"):
            z.extractall(folder)  # zipfile drops '..' and absolute paths
    return folder, zip_path, job


def switch_code(cloud, job_name, job):
    """The job's branch, newest commit; restarts this worker when its own file changed (the job then
    waits, queued, and is taken again by the new worker)."""
    try:
        commit, changed = use_code(job["code"])
    except RuntimeError as e:
        # GitHub not reachable from the server (Nov 15: "Failed to connect to github.com port 443"): a job that wants
        # the branch the checkout is on runs with the code that is here (pulled by hand), and says so
        git = lambda *a: subprocess.run(["git", "-C", PROJECT_DIR, *a], capture_output=True, text=True).stdout.strip()
        if git("rev-parse", "--abbrev-ref", "HEAD") != job["code"]:
            raise
        commit = git("log", "-1", "--format=%h %s")
        print(f"[{time.strftime('%H:%M')}] {e}; running with the code here: {commit}", flush=True)
        cloud.write_status(job_name, "running", f"GitHub not reachable: the code here, {job['code']} at {commit}")
        return
    print(f"[{time.strftime('%H:%M')}] code: {job['code']} at {commit}", flush=True)
    if changed:
        cloud.write_status(job_name, "queued", f"the worker restarts with the new code ({commit})")
        os.execv(sys.executable, [sys.executable, "-u", os.path.abspath(__file__), *sys.argv[1:]])
    cloud.write_status(job_name, "running", f"code: {job['code']} at {commit}")


def run(job_name, folder, zip_path, job, gpu):
    """Runs a prepared job on this GPU (in its own thread, with its own cloud connection)."""
    cloud = Cloud()
    try:
        execute(cloud, job_name, folder, zip_path, job, gpu)
    except Exception as e:
        traceback.print_exc()
        cloud.write_status(job_name, "failed", f"{type(e).__name__}: {e}"[:500])


def execute(cloud, job_name, folder, zip_path, job, gpu):
    command = command_for(job, folder, zip_path, gpu)
    print(f"[{time.strftime('%H:%M')}] {job_name} on GPU {gpu}: {' '.join(command[2:])}", flush=True)
    # the models are on the server: a proxy hiccup must not end a job
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1"}
    process = subprocess.Popen(command, cwd=PROJECT_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    results, tail, line, last_report = [], [], b"", 0.0
    while True:
        char = process.stdout.read(1)
        if not char:
            break
        if char not in (b"\r", b"\n"):
            line += char
            continue
        text = line.decode(errors="replace").strip()
        line = b""
        if not text:
            continue
        tail = (tail + [text])[-30:]
        found = re.match(r"(?:Done|Result): (.+\.(?:glb|zip))$", text)
        if found:
            results.append(os.path.join(PROJECT_DIR, found.group(1)) if not os.path.isabs(found.group(1)) else found.group(1))
        if char == b"\n":
            print(text, flush=True)
        if time.time() - last_report > 20:  # progress for Blender / cloud.py status
            try:
                cloud.write_status(job_name, "running", f"GPU {gpu}: {text[:150]}")
            except Exception as e:  # only the progress line is lost; the job goes on (and keeps its GPU)
                print(f"    progress not written: {type(e).__name__}: {e}", flush=True)
            last_report = time.time()
    if process.wait() != 0 or not results:
        cloud.write_status(job_name, "failed", " | ".join(tail[-4:])[:500])
        print(f"    failed: {tail[-3:]}", flush=True)
        return
    names = []
    for path in results:
        cloud.write_status(job_name, "running", f"uploading {os.path.basename(path)}")
        name = f"{job_name}__{os.path.basename(path)}"
        cloud.upload(path, name)
        names.append(name)
    cloud.write_status(job_name, "done", f"{len(names)} result(s)", names)
    print(f"    done: {names}", flush=True)


def free_gpus(running):
    """The GPUs to start jobs on now: free ones (not ours, almost no memory in use), least used first.
    With nothing of ours running and no GPU free, the least used one (as before: never wait forever)."""
    memory = gpu_memory()
    ours = {gpu for _, gpu in running.values()}
    free = sorted((used, gpu) for gpu, used in memory.items() if gpu not in ours and used < FREE_MIB)
    if not free and not running and memory:
        free = [min((used, gpu) for gpu, used in memory.items())]
    return [gpu for _, gpu in free]


def answer_ping(cloud, job_name, running):
    """Answers Blender's connection test: which code this worker runs and how busy the GPUs are."""
    commit = subprocess.run(["git", "-C", PROJECT_DIR, "log", "-1", "--format=%h"],
                            capture_output=True, text=True).stdout.strip() or "?"
    memory = gpu_memory()
    free = sum(1 for used in memory.values() if used < FREE_MIB)
    gpus = f"{free} of {len(memory)} GPUs free" if memory else "no GPU found"
    cloud.write_status(job_name, "done", f"worker answered: code {commit}, {gpus}, {len(running)} job(s) of ours running")
    print(f"[{time.strftime('%H:%M')}] {job_name}: answered", flush=True)


def start_jobs(cloud, running):
    """Starts the queued jobs on the free GPUs, one per GPU. A job that asks for new code of a branch
    waits until nothing else of ours runs (the code under the running jobs must not change)."""
    for name in sorted(cloud.list()):
        job_name = name[:-4]
        if not name.endswith(".zip") or job_name in running:
            continue
        status = cloud.read_status(job_name)
        if status is None or status["state"] != "queued":
            continue
        if job_name.startswith("ping_"):
            answer_ping(cloud, job_name, running)
            continue
        gpus = free_gpus(running)
        if not gpus:
            return
        try:
            folder, zip_path, job = prepare(cloud, job_name)
            if job.get("code"):
                if running and not code_is_current(job["code"]):
                    cloud.write_status(job_name, "queued", "waiting until the running jobs are done (new code)")
                    continue
                if not running:
                    switch_code(cloud, job_name, job)
        except Exception as e:
            traceback.print_exc()
            cloud.write_status(job_name, "failed", f"{type(e).__name__}: {e}"[:500])
            continue
        thread = threading.Thread(target=run, args=(job_name, folder, zip_path, job, gpus[0]), daemon=True)
        running[job_name] = (thread, gpus[0])
        thread.start()
        time.sleep(20)  # let it take its GPU memory before looking at the GPUs again


def main():
    parser = argparse.ArgumentParser(description="Run the jobs from the Sciebo cloud on this GPU server")
    parser.add_argument("--interval", type=int, default=30, help="seconds between looks into the cloud (default 30)")
    parser.add_argument("--once", action="store_true", help="look once, run what is there, then stop")
    args = parser.parse_args()
    try:
        import o_voxel  # noqa: F401
    except ImportError:
        raise SystemExit("Wrong Python: first run  source activate.sh  then start the worker again.")
    cloud = Cloud()
    print(f"Watching the cloud folder {cloud.folder}/ every {args.interval} s, one job per free GPU "
          f"(stop with Ctrl+C)", flush=True)
    running = {}  # job name: (thread, GPU)
    while True:
        for job_name in [j for j, (thread, _) in running.items() if not thread.is_alive()]:
            del running[job_name]
        try:
            start_jobs(cloud, running)
        except Exception as e:  # the cloud or the network was away: try again next round
            print(f"[{time.strftime('%H:%M')}] cloud not reachable: {type(e).__name__}: {e}", flush=True)
        if args.once:
            for thread, _ in list(running.values()):
                thread.join()
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
