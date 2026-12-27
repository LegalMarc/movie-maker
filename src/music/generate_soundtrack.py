#!/usr/bin/env python3
"""
ACE-Step 1.5 standalone soundtrack generator for Movie Maker (runs inside the ACE venv).

Two modes:

* single job (back-compat): ``--prompt ... --duration ... --output ...``
* worker/batch: ``--jobs jobs.json`` loads the DiT and LM once and renders every job in the
  file, so a 30-render score pays the ~20 s model load once instead of 30 times. The jobs file
  is a JSON list of objects with ``output`` plus any GenerationParams field names
  (``caption``, ``lyrics``, ``bpm``, ``keyscale``, ``timesignature``, ``duration``, ``seed``,
  ``task_type``, ``src_audio``, ``repainting_start``, ``repainting_end``, ``thinking`` ...).
  Jobs whose output already exists are skipped. One JSON line per job is printed to stdout
  prefixed with ``RESULT `` so the parent can follow progress.

Nothing here knows about any project; musical intent arrives as parameters.
"""

import argparse
import json
import os
import sys
import time
import shutil
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

os.environ["ACESTEP_LM_BACKEND"] = "mlx"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("ACESTEP_MLX_VAE_CHUNK", "256")
for var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
    os.environ.pop(var, None)

# Fields a job may set. Anything else in a job dict is rejected so typos fail loudly.
JOB_FIELDS = {
    "task_type", "caption", "lyrics", "instrumental", "bpm", "keyscale", "timesignature",
    "duration", "seed", "inference_steps", "shift", "thinking", "src_audio", "reference_audio",
    "repainting_start", "repainting_end", "repaint_mode", "repaint_strength",
    "repaint_latent_crossfade_frames", "repaint_wav_crossfade_sec", "chunk_mask_mode",
    "audio_cover_strength", "cover_noise_strength", "use_cot_metas", "use_cot_caption",
    "use_cot_language", "lm_temperature", "lm_cfg_scale", "vocal_language", "instruction",
    "guidance_scale", "enable_normalization", "normalization_db", "infer_method",
}


def parse_args():
    p = argparse.ArgumentParser(description="ACE-Step 1.5 Music Generator")
    p.add_argument("--jobs", type=Path, default=None, help="Batch mode: JSON list of jobs")
    p.add_argument("--serve", action="store_true", help="Persistent worker: read one JSON job per stdin line, print RESULT lines")
    p.add_argument("--prompt", type=str, default=None, help="Caption / style prompt")
    p.add_argument("--lyrics", type=str, default="[instrumental]", help="Structure-tagged lyrics")
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bpm", type=int, default=None)
    p.add_argument("--keyscale", type=str, default="")
    p.add_argument("--timesignature", type=str, default="")
    p.add_argument("--task", type=str, default="text2music")
    p.add_argument("--src-audio", type=str, default=None)
    p.add_argument("--repaint-start", type=float, default=0.0)
    p.add_argument("--repaint-end", type=float, default=-1.0)
    p.add_argument("--no-thinking", action="store_true", help="Skip the 5Hz LM planner (DiT only)")
    return p.parse_args()


def load_handlers(need_llm: bool = True):
    from loguru import logger
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler

    checkpoint_dir = SCRIPT_DIR / "checkpoints"
    t0 = time.time()
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=str(SCRIPT_DIR), config_path="acestep-v15-turbo", device="auto", offload_to_cpu=False
    )
    if not ok:
        logger.error(f"DiT initialization failed: {msg}")
        sys.exit(1)
    logger.info(f"DiT loaded in {time.time() - t0:.1f}s")
    llm = LLMHandler()
    if need_llm:
        t0 = time.time()
        model = "acestep-5Hz-lm-1.7B"
        if not (checkpoint_dir / model).exists() and (checkpoint_dir / "acestep-5Hz-lm-0.6B").exists():
            model = "acestep-5Hz-lm-0.6B"
        msg, ok = llm.initialize(
            checkpoint_dir=str(checkpoint_dir), lm_model_path=model, backend="mlx",
            device="auto", offload_to_cpu=False, dtype=None,
        )
        if not ok:
            logger.error(f"LLM initialization failed: {msg}")
            sys.exit(1)
        logger.info(f"LLM loaded in {time.time() - t0:.1f}s")
    return dit, llm


def run_job(dit, llm, job: dict, save_dir: Path) -> dict:
    from acestep.inference import GenerationParams, GenerationConfig, generate_music

    bad = set(job) - JOB_FIELDS - {"output", "id"}
    if bad:
        raise ValueError(f"unknown job fields: {sorted(bad)}")
    kw = {k: v for k, v in job.items() if k in JOB_FIELDS}
    kw.setdefault("task_type", "text2music")
    kw.setdefault("thinking", True)
    kw.setdefault("lyrics", "[instrumental]")
    kw.setdefault("inference_steps", 8)
    kw.setdefault("guidance_scale", 1.0)
    kw.setdefault("shift", 3.0)
    kw["bpm"] = int(kw["bpm"]) if kw.get("bpm") else None
    kw["timesignature"] = str(kw.get("timesignature") or "")
    kw["keyscale"] = str(kw.get("keyscale") or "")
    if kw["task_type"] != "text2music":
        kw["thinking"] = False  # the LM planner is skipped for repaint/cover anyway
    params = GenerationParams(**kw)
    config = GenerationConfig(batch_size=1, audio_format="wav", use_random_seed=False, seeds=[int(kw.get("seed", 42))])
    t0 = time.time()
    result = generate_music(dit, llm, params=params, config=config, save_dir=str(save_dir))
    elapsed = time.time() - t0
    if not (result.success and result.audios):
        return {"id": job.get("id"), "ok": False, "error": f"{result.error} {result.status_message}", "sec": elapsed}
    out = Path(job["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(result.audios[0]["path"]), out)
    # housekeeping: the copy above is the deliverable; do not let output/soundtrack_tmp accumulate
    for a in result.audios:
        try:
            Path(a["path"]).unlink()
        except OSError:
            pass
    meta = {}
    try:
        meta = {k: v for k, v in (result.extra_outputs or {}).items() if isinstance(v, (int, float, str))}
    except Exception:
        pass
    return {"id": job.get("id"), "ok": True, "output": str(out), "sec": elapsed, "meta": meta}


def main():
    args = parse_args()
    save_dir = SCRIPT_DIR / "output" / "soundtrack_tmp"
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.serve:
        dit, llm = load_handlers(need_llm=True)
        print("READY", flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line or line == "quit":
                break
            j = json.loads(line)
            try:
                out = Path(j["output"])
                if out.exists() and out.stat().st_size > 10000:
                    res = {"id": j.get("id"), "ok": True, "skipped": True, "output": j["output"]}
                else:
                    res = run_job(dit, llm, j, save_dir)
            except Exception as e:
                res = {"id": j.get("id"), "ok": False, "error": repr(e)}
            print("RESULT " + json.dumps(res), flush=True)
        return

    if args.jobs:
        jobs = json.loads(Path(args.jobs).read_text())
        todo = [j for j in jobs if not (Path(j["output"]).exists() and Path(j["output"]).stat().st_size > 10000)]
        for j in jobs:
            if j not in todo:
                print("RESULT " + json.dumps({"id": j.get("id"), "ok": True, "skipped": True, "output": j["output"]}), flush=True)
        if not todo:
            return
        dit, llm = load_handlers(need_llm=any(j.get("thinking", True) and j.get("task_type", "text2music") == "text2music" for j in todo))
        for j in todo:
            try:
                res = run_job(dit, llm, j, save_dir)
            except Exception as e:  # keep the worker alive; parent decides what to do
                res = {"id": j.get("id"), "ok": False, "error": repr(e)}
            print("RESULT " + json.dumps(res), flush=True)
        return

    if not args.prompt or not args.output:
        print("--prompt and --output are required in single-job mode", file=sys.stderr)
        sys.exit(2)
    job = {
        "caption": args.prompt, "lyrics": args.lyrics, "duration": args.duration, "output": str(args.output),
        "inference_steps": args.steps, "seed": args.seed, "bpm": args.bpm, "keyscale": args.keyscale,
        "timesignature": args.timesignature, "task_type": args.task, "thinking": not args.no_thinking,
        "repainting_start": args.repaint_start, "repainting_end": args.repaint_end,
    }
    if args.src_audio:
        job["src_audio"] = args.src_audio
    dit, llm = load_handlers(need_llm=job["thinking"] and args.task == "text2music")
    res = run_job(dit, llm, job, save_dir)
    print("RESULT " + json.dumps(res), flush=True)
    if not res["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
