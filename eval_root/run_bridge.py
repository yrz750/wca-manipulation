"""Run the official RoboTwin bridge with FMoT's `robotwin_infer` module.

The bridge (RoboTwin/eval_vla_bridge.py) is a symlink into the LiLa-WAM repo, so
Python puts that repo first on sys.path and `from robotwin_infer import ...` would
load the official LiLa module even with --vla_root pointing here. Registering our
module under the same name first makes the unmodified bridge use FMoT.

  python run_bridge.py <bridge.py> <bridge args...>

Fixed evaluation seeds (the bridge file itself stays unmodified; we swap its module-level
`eval_policy`, which `main()` looks up at call time):

  FMOT_GEN_SEEDS=<out.json>   expert-only: record the first `--test_num` seeds per task whose scripted
                              expert succeeds (the bridge's own expert check); no policy is loaded.
  FMOT_SEED_LIST=<seeds.json> evaluate exactly these seeds (no expert check), so that different models
                              see the same scenes. The official loop re-runs the expert per evaluation
                              and its outcome is not reproducible across runs (plan 2: only 28-50 of 50
                              seeds overlapped between two models).
seeds.json layout: {"<task_config>": {"<task>": [seed, ...]}}.

  FMOT_RECORD_CC=<out dir>    (with FMOT_SEED_LIST) expert-only: run the scripted expert on the fixed seeds and record,
                              per arm, the TCP in the head-camera frame at each gripper open/close event, sampled at
                              RoboTwin's own data-saving points (as the demonstrations were). The oracle contact context
                              of design v4 (E0); writes <out dir>/<task_config>/<task>.json.
"""

import importlib.util
import json
import os
import runpy
import subprocess
import sys
import types
from pathlib import Path

here = Path(__file__).resolve().parent
bridge = sys.argv[1]
sys.argv = [bridge] + sys.argv[2:]
GEN, LIST = os.environ.get("FMOT_GEN_SEEDS"), os.environ.get("FMOT_SEED_LIST")
REC = os.environ.get("FMOT_RECORD_CC")

OFFICIAL = os.environ.get("FMOT_OFFICIAL_INFER")  # evaluate an official LiLa checkpoint with its own robotwin_infer

if OFFICIAL:  # register the official module from --vla_root explicitly: this directory (first on sys.path) holds ours
    vla_root = Path(sys.argv[sys.argv.index("--vla_root") + 1])
    sys.path.insert(1, str(vla_root))  # its own imports (models/, utils/) resolve from the official source
    spec = importlib.util.spec_from_file_location("robotwin_infer", vla_root / "robotwin_infer.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["robotwin_infer"] = module
    spec.loader.exec_module(module)
elif GEN or REC:  # no policy needed: a stub keeps the bridge from loading any checkpoint
    class _NoPolicy:
        def __init__(self, *a, **k):
            pass
    sys.modules["robotwin_infer"] = types.SimpleNamespace(RobotWinInference=_NoPolicy)
else:
    spec = importlib.util.spec_from_file_location("robotwin_infer", here / "robotwin_infer.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["robotwin_infer"] = module
    spec.loader.exec_module(module)

if not (GEN or LIST or REC):
    runpy.run_path(bridge, run_name="__main__")
    sys.exit(0)

g = runpy.run_path(bridge, run_name="fmot_bridge")  # definitions only; its __main__ block is replayed below


def gen_seeds(task_name, TASK_ENV, args, model, st_seed, test_num=100, video_size=None, instruction_type=None):
    """The expert-check half of the official eval_policy loop; records seeds instead of evaluating."""
    seeds, now_seed = [], st_seed
    args["eval_mode"] = True
    args["render_freq"] = 0
    while len(seeds) < test_num:
        try:
            TASK_ENV.setup_demo(now_ep_num=len(seeds), seed=now_seed, is_test=True, **args)
            TASK_ENV.play_once()
            TASK_ENV.close_env()
            if TASK_ENV.plan_success and TASK_ENV.check_success():
                seeds.append(now_seed)
        except Exception as e:  # same treatment as the bridge: unstable or failing seeds are skipped
            print("expert error:", e)
            TASK_ENV.close_env()
        now_seed += 1
    out = Path(GEN)
    data = json.loads(out.read_text()) if out.exists() else {}
    data.setdefault(args["task_config"], {})[args["task_name"]] = seeds
    out.write_text(json.dumps(data, indent=1))
    print(f"{args['task_config']}/{args['task_name']}: {len(seeds)} seeds, last {seeds[-1]}")
    TASK_ENV.suc = 0
    return now_seed, 0


def fixed_eval(task_name, TASK_ENV, args, model, st_seed, test_num=100, video_size=None, instruction_type=None):
    """The official eval_policy loop over a fixed seed list, without the per-run expert check.
    The instruction is left empty: FMoT conditions on the task vector, not on language."""
    seeds = json.load(open(LIST))[args["task_config"]][args["task_name"]][:test_num]
    assert len(seeds) == test_num, f"{args['task_name']}: {len(seeds)} seeds listed, {test_num} requested"
    print(f"\033[34mTask Name: {args['task_name']}\033[0m (fixed seeds {seeds[0]}..{seeds[-1]})")
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0
    clear_cache_freq = args["clear_cache_freq"]
    args["eval_mode"] = True
    EPISODES[args["task_name"]] = episodes = []
    for now_id, now_seed in enumerate(seeds):
        # RoboTwin's object-stability check is not deterministic for a given seed (the official loop just
        # moves on to the next seed, which is why seed sets drifted between runs). Retry the same seed;
        # a seed that never settles is recorded as skipped and must be dropped for every model compared.
        for attempt in range(SETUP_RETRIES):
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                break
            except Exception as e:
                print(f"setup failed (seed {now_seed}, attempt {attempt + 1}/{SETUP_RETRIES}):", e)
                TASK_ENV.close_env()
                # a transient GPU OOM while the robot's planners are built leaves the cached robot without them,
                # and every later setup of this task would fail: drop it so the next attempt builds a new one
                robot = getattr(TASK_ENV, "robot", None)
                if robot is not None and not (hasattr(robot, "left_planner") and hasattr(robot, "right_planner")):
                    del TASK_ENV.robot
                    print("dropped the robot left without planners; rebuilt on the next attempt")
                torch.cuda.empty_cache()
        else:
            episodes.append({"seed": now_seed, "skipped": True})
            print(f"SKIPPED seed {now_seed}")
            continue
        TASK_ENV.set_instruction(instruction="")
        if TASK_ENV.eval_video_path is not None:
            ffmpeg = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                 "-video_size", video_size, "-framerate", "10", "-i", "-", "-pix_fmt", "yuv420p",
                 "-vcodec", "libx264", "-crf", "23", f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}.mp4"],
                stdin=subprocess.PIPE)
            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)
        succ = False
        if hasattr(model, "set_episode"):  # per-seed episode context (design v4: the seed's recorded contact anchors)
            model.set_episode(now_seed, args["task_config"])
        model.reset()
        print("TASK_ENV.step_lim:", TASK_ENV.step_lim)
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            TASK_ENV.take_action(model.step(TASK_ENV.get_obs(), ""), action_type="qpos")
            if TASK_ENV.eval_success:
                succ = True
                break
        if TASK_ENV.eval_video_path is not None:
            TASK_ENV._del_eval_video_ffmpeg()
        TASK_ENV.suc += int(succ)
        episodes.append({"seed": now_seed, "success": succ, "steps": int(TASK_ENV.take_action_cnt)})
        print("\033[92mSuccess!\033[0m" if succ else "\033[91mFail!\033[0m")
        TASK_ENV.close_env(clear_cache=((now_id + 2) % clear_cache_freq == 0))  # the bridge's (succ_seed + 1)
        TASK_ENV.test_num += 1
        print(f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | "
              f"\033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
              f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => "
              f"\033[95m{round(TASK_ENV.suc / TASK_ENV.test_num * 100, 1)}%\033[0m, "
              f"current seed: \033[90m{now_seed}\033[0m\n")
    return seeds[-1] + 1, TASK_ENV.suc


def _drop_robot_without_planners(TASK_ENV):
    robot = getattr(TASK_ENV, "robot", None)
    if robot is not None and not (hasattr(robot, "left_planner") and hasattr(robot, "right_planner")):
        del TASK_ENV.robot


def record_cc(task_name, TASK_ENV, args, model, st_seed, test_num=100, video_size=None, instruction_type=None):
    """Expert rollouts on the fixed seeds -> per arm, the gripper events [u, v, log z, closes] (lila_fmot.packed)."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    sys.path.insert(0, str(here.parent))
    from lila_fmot.packed import anchor_features, gripper_events
    from lila_fmot.sources.robotwin import TCP_OFFSET_M

    seeds = json.load(open(LIST))[args["task_config"]][args["task_name"]][:test_num]
    args["eval_mode"] = True
    args["render_freq"] = 0
    out, intr = {}, None
    for now_id, seed in enumerate(seeds):
        rec = None
        for attempt in range(SETUP_RETRIES):
            frames = []

            def snap():  # replaces _take_picture: the points where the demonstrations were saved
                cam = TASK_ENV.cameras.get_config()["head_camera"]
                ext = np.asarray(cam["extrinsic_cv"], np.float64)
                row = []
                for side in ("left", "right"):
                    pose = np.asarray(TASK_ENV.get_arm_pose(side), np.float64)
                    tcp = pose[:3] + Rotation.from_quat(pose[[4, 5, 6, 3]]).apply([TCP_OFFSET_M, 0.0, 0.0])
                    row.append((ext[:3, :3] @ tcp + ext[:3, 3], float(getattr(TASK_ENV.robot, f"get_{side}_gripper_val")()),
                                pose[3:7].tolist()))
                frames.append(row)
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=seed, is_test=True, **args)
                TASK_ENV._take_picture = snap
                if intr is None:
                    intr = np.asarray(TASK_ENV.cameras.get_config()["head_camera"]["intrinsic_cv"]).tolist()
                TASK_ENV.play_once()
                ok = bool(TASK_ENV.plan_success and TASK_ENV.check_success())
            except Exception as e:
                print(f"expert failed (seed {seed}, attempt {attempt + 1}/{SETUP_RETRIES}):", e)
                ok = False
            TASK_ENV.close_env()
            _drop_robot_without_planners(TASK_ENV)
            torch.cuda.empty_cache()
            if ok and frames:
                rec = frames
                break
        if rec is None:
            out[str(seed)] = None
            print(f"NO EXPERT seed {seed}")
            continue
        pts = np.array([[r[h][0] for h in range(2)] for r in rec])
        opening = np.clip(np.array([[r[h][1] for h in range(2)] for r in rec]), 0.0, 1.0)
        ev = gripper_events(opening)
        quats = [[r[h][2] for h in range(2)] for r in rec]
        out[str(seed)] = {side: [anchor_features(pts[e, h]).tolist() + [int(c)] + list(quats[e][h]) for e, c in ev[h]]
                          for h, side in enumerate(("left", "right"))}  # [u, v, log z, closes, qw, qx, qy, qz]
        print(f"seed {seed}: events left {len(ev[0])} right {len(ev[1])}")
    d = Path(REC) / args["task_config"]
    d.mkdir(parents=True, exist_ok=True)
    json.dump({"task": args["task_name"], "intrinsic_cv": intr, "seeds": out}, open(d / f"{args['task_name']}.json", "w"))
    TASK_ENV.suc = 0
    return seeds[-1] + 1, 0


# run_path returns a copy of the module globals; patch the dict main() actually resolves names in
SETUP_RETRIES = 5
EPISODES = {}  # task -> per-episode records (fixed-seed mode)
g["main"].__globals__["eval_policy"] = record_cc if REC else (gen_seeds if GEN else fixed_eval)

# ---- the bridge's __main__ block, replayed with g["main"] (which now calls the swapped eval_policy)
from script.test_render import Sapien_TEST  # noqa: E402
import torch  # noqa: E402

Sapien_TEST()
usr_args = g["parse_args_and_config"]()
results = []
for t_name in usr_args["task_names"]:
    print(f"\n{'=' * 20} Start: {t_name} {'=' * 20}")
    usr_args["task_name"] = t_name
    suc_num = g["main"](usr_args)
    eps = [e for e in EPISODES.get(t_name, []) if not e.get("skipped")]
    n = len(eps) if t_name in EPISODES else usr_args["test_num"]
    results.append({"task_name": t_name, "success": suc_num, "test_num": n, "success_rate": suc_num / max(1, n),
                    "episodes": EPISODES.get(t_name)})
    del usr_args["task_name"]
    torch.cuda.empty_cache()
    if usr_args.get("result_json") and not (GEN or REC):  # written after every task, so a crash keeps finished tasks
        os.makedirs(os.path.dirname(usr_args["result_json"]), exist_ok=True)
        with open(usr_args["result_json"], "w") as f:
            json.dump({"results": results}, f, indent=2)
for r in results:
    print(f" - {r['task_name']}: {r['success']}/{r['test_num']} ({r['success_rate'] * 100:.1f}%)")
if usr_args.get("result_json") and not (GEN or REC):
    os.makedirs(os.path.dirname(usr_args["result_json"]), exist_ok=True)
    with open(usr_args["result_json"], "w") as f:
        json.dump({"results": results}, f, indent=2)
