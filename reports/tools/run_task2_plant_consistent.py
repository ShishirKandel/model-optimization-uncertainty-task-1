"""Separate preregistered balance-supervised FLC experiment; original runs are read-only.

Stages: probe (training only), develop (training/validation), evaluate (frozen
reserved nominal and stress scenarios), export (saved outputs, no simulations).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from dataclasses import asdict
import hashlib
import json
import numbers
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from task2.config import manual_parameters
from task2.flc import MamdaniFLC
from task2.flc_genome import decode_genome, encode_parameters, genome_bounds, repair_genome
from task2.genetic import GAConfig, real_coded_ga

CONFIG = ROOT / "configs/task2_plant_consistent_20260907.json"
PROTOCOL_SHA = "d443510d58ae168b6777c4ab73abec92fe2bf8fb87f8dcbf309d7231691b37b2"
ART = ROOT / "artifacts/task2-plant-consistent-20260907" / PROTOCOL_SHA[:16]
TABLES = ROOT / "reports/assets/tables/task2"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read_protocol():
    payload = CONFIG.read_bytes()
    assert digest(payload) == PROTOCOL_SHA, "Preregistered configuration changed."
    protocol = json.loads(payload)
    record = json.loads((ART / "preregistered_protocol.json").read_text())
    assert record["protocol_sha256"] == PROTOCOL_SHA and record["protocol"] == protocol
    return protocol


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite experiment evidence: {path}")
    payload = json.dumps(value, default=json_default, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".pending")
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    temporary.replace(path)


@contextmanager
def stage_lock(name):
    path = ART / (name + ".lock")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(datetime.now(timezone.utc).isoformat())
    try:
        yield
    finally:
        path.unlink()


def source_record():
    paths = [Path(__file__), CONFIG, ROOT / "configs/task2.yaml", ROOT / "requirements.lock.txt"]
    paths += [ROOT / "src/task2" / name for name in
              ("config.py", "contracts.py", "flc.py", "membership.py", "flc_genome.py", "genetic.py")]
    files = [{"path":p.relative_to(ROOT).as_posix(), "sha256":digest(p.read_bytes())} for p in paths]
    identity = digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
    return {"sha256":identity, "files":files}


def valid_scalar(value):
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value)


def automatic_commands(controller, preferred, room, outdoor, zero_output=None):
    """Automatic valid-input mode; caller handles manual/fault precedence first."""
    preferred, room, outdoor = np.broadcast_arrays(preferred, room, outdoor)
    if not (np.isfinite(preferred).all() and np.isfinite(room).all() and np.isfinite(outdoor).all()):
        raise ValueError("Automatic commands require finite temperatures.")
    feedforward = 100.0 * (preferred - outdoor) / (8.0 * 4.0)
    if controller is None:
        return np.clip(feedforward, -100.0, 100.0)
    p = controller.parameters
    error = np.clip(preferred-room, *p.error_universe).reshape(-1)
    bounded_outdoor = np.clip(outdoor, *p.outdoor_universe).reshape(-1)
    if zero_output is None:
        zero_output = controller.predict(np.zeros_like(error), bounded_outdoor).command
    feedback = controller.predict(error, bounded_outdoor).command - np.asarray(zero_output).reshape(-1)
    return np.clip(feedforward.reshape(-1) + feedback, -100.0, 100.0).reshape(preferred.shape)


def supervised_command(controller, preferred, room, outdoor, *, manual_override=None):
    """Scalar public guard; neither feedforward nor inference bypasses an override/fault."""
    if manual_override is not None:
        if not valid_scalar(manual_override):
            return 0.0, "invalid_manual_override"
        return float(np.clip(manual_override, -100, 100)), "manual_override"
    if not all(valid_scalar(x) for x in (preferred, room, outdoor)):
        return 0.0, "sensor_fault"
    command = float(automatic_commands(controller, np.array([preferred]), np.array([room]), np.array([outdoor]))[0])
    clipped = not (-8 <= preferred-room <= 8 and -10 <= outdoor <= 40)
    return command, "input_clipped" if clipped else "automatic"


def batch_for(protocol, partition):
    scenarios = protocol[partition]
    settings = protocol["simulation"]
    steps = int(round(settings["duration_hours"] * 60 / settings["time_step_minutes"]))
    dt = settings["time_step_minutes"] / 60
    times = np.arange(steps+1) * dt
    preferred = np.array([[s["preferred_c"]]*(steps+1) for s in scenarios], dtype=float)
    outdoor = np.array([[s["outdoor_c"]]*(steps+1) for s in scenarios], dtype=float)
    for i, scenario in enumerate(scenarios):
        if "preferred_step_hour" in scenario:
            preferred[i, times >= scenario["preferred_step_hour"]] = scenario["preferred_after_c"]
        if "outdoor_step_hour" in scenario:
            outdoor[i, times >= scenario["outdoor_step_hour"]] = scenario["outdoor_after_c"]
    return {"scenarios":scenarios, "times":times, "preferred":preferred, "outdoor":outdoor,
            "initial":np.array([s["initial_room_c"] for s in scenarios], dtype=float),
            "tau":np.array([s.get("tau_hours", settings["tau_hours"]) for s in scenarios]),
            "gain":np.array([s.get("gain_c_per_hour", settings["gain_c_per_hour"]) for s in scenarios])}


def simulate(controller, batch):
    """Vectorise independent rooms only; no cross-room controller state is shared."""
    preferred, outdoor, times = batch["preferred"], batch["outdoor"], batch["times"]
    dt = times[1]-times[0]
    room = np.empty_like(preferred)
    room[:,0] = batch["initial"]
    commands = np.empty((len(room), len(times)-1))
    zeros = None
    if controller is not None:
        unique, inverse = np.unique(np.clip(outdoor[:,:-1], -10, 40), return_inverse=True)
        base = controller.predict(np.zeros_like(unique), unique).command
        zeros = base[inverse].reshape(commands.shape)
    for step in range(len(times)-1):
        commands[:,step] = automatic_commands(controller, preferred[:,step], room[:,step], outdoor[:,step],
                                             None if zeros is None else zeros[:,step])
        room[:,step+1] = room[:,step] + dt * ((outdoor[:,step]-room[:,step])/batch["tau"]
                                                + batch["gain"]*commands[:,step]/100)
    assert np.isfinite(room).all() and np.isfinite(commands).all()
    return room, commands


def objective_for(genome, batch, protocol):
    controller = MamdaniFLC(decode_genome(genome))
    room, commands = simulate(controller, batch)
    error = batch["preferred"][:,1:] - room[:,1:]
    settings = protocol["objective"]
    last = batch["times"][1:] > batch["times"][-1]-settings["late_window_hours"]
    tracking = np.sqrt(np.mean(error**2, axis=1))
    late = np.mean(abs(error[:,last]), axis=1)
    value = np.mean(tracking + settings["late_error_weight"]*late)
    value += settings["effort_weight"]*np.mean(abs(commands))/100
    value += settings["command_change_weight"]*np.mean(abs(np.diff(commands,axis=1)))
    return float(value)


def trace_metrics(times, error, commands, last_change, criteria):
    dt = times[1]-times[0]
    post_error = error[1:]
    last = times[1:] >= times[-1]-criteria["last_window_hours"]-1e-12
    band = criteria["diagnostic_band_c"]
    settled = [i for i,t in enumerate(times) if t >= last_change-1e-12 and np.all(abs(error[i:]) <= band)]
    last_max = float(np.max(abs(post_error[last])))
    final = float(abs(error[-1]))
    return {"tracking_rmse_c":float(np.sqrt(np.mean(post_error**2))),
            "tracking_mae_c":float(np.mean(abs(post_error))),
            "iae_c_hours":float(np.sum(abs(post_error))*dt),
            "final_error_c":float(error[-1]), "final_absolute_error_c":final,
            "last_window_max_error_c":last_max,
            "within_band_percent":float(np.mean(abs(post_error)<=band)*100),
            "settling_hours_after_last_change":float(times[settled[0]]-last_change) if settled else None,
            "saturation_percent":float(np.mean(abs(commands)>=criteria["saturation_threshold_percent"])*100),
            "effort_percent_hours":float(np.sum(abs(commands))*dt),
            "passed":bool(final<=criteria["final_absolute_error_c"] and last_max<=band)}


def selected_record():
    record = json.loads((ART/"development.json").read_text())
    assert record["protocol_sha256"] == PROTOCOL_SHA
    assert record["source"]["sha256"] == source_record()["sha256"], "Executed source changed after selection."
    return record


def probe():
    protocol = read_protocol()
    batch = batch_for(protocol, "training")
    genome = encode_parameters(manual_parameters())
    start = time.perf_counter()
    score = objective_for(genome, batch, protocol)
    elapsed = time.perf_counter()-start
    return {"scope":"training only; no reserved trajectories evaluated", "manual_training_objective":score,
            "seconds_per_genome":elapsed, "estimated_training_seconds":elapsed*protocol["ga"]["training_genome_evaluations"]}


def develop():
    protocol = read_protocol()
    if (ART/"development.json").exists():
        return selected_record()
    with stage_lock("development"):
        source = source_record()
        source_dir = ART/"source"
        source_dir.mkdir(exist_ok=True)
        for record in source["files"]:
            target = source_dir/record["path"]
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                shutil.copyfile(ROOT/record["path"],target)
            assert digest(target.read_bytes()) == record["sha256"]
        training = batch_for(protocol,"training")
        validation = batch_for(protocol,"validation")
        ga = protocol["ga"]
        config = GAConfig(**{k:v for k,v in ga.items() if k not in
                            {"seeds","genome_length","training_genome_evaluations"}})
        manual = encode_parameters(manual_parameters())
        candidates = [{"seed":0,"generation":-1,"genome":manual.tolist(),
                       "validation_objective":objective_for(manual,validation,protocol),
                       "origin":"untuned manual anchor"}]
        training_calls = 0
        start = time.perf_counter()
        for seed in ga["seeds"]:
            path = ART/f"seed-{seed}.json"
            if path.exists():
                record = json.loads(path.read_text())
                assert record["source_sha256"]==source["sha256"]
            else:
                def objective(population):
                    return np.array([objective_for(g,training,protocol) for g in population])
                seed_start = time.perf_counter()
                result = real_coded_ga(objective,genome_bounds(),config,
                    np.random.Generator(np.random.PCG64(seed)),repair=repair_genome,initial_genomes=manual)
                checkpoints = [{"seed":seed,"generation":generation,"genome":genome.tolist(),
                    "validation_objective":objective_for(genome,validation,protocol),"origin":"training-best checkpoint"}
                    for generation,genome in enumerate(result.generation_best_genomes)]
                record = {"source_sha256":source["sha256"],"seed":seed,"evaluations":result.evaluations,
                          "seconds":time.perf_counter()-seed_start,"history":result.history.tolist(),
                          "checkpoints":checkpoints}
                write_json(path,record)
            training_calls += record["evaluations"]
            candidates.extend(record["checkpoints"])
            print(f"Seed {seed}: {record['evaluations']} training evaluations, {record['seconds']:.1f} seconds",flush=True)
        assert training_calls == ga["training_genome_evaluations"]
        selected = min(candidates,key=lambda c:(c["validation_objective"],c["seed"],c["generation"]))
        record = {"protocol_sha256":PROTOCOL_SHA,"source":source,
                  "selected_at_utc":datetime.now(timezone.utc).isoformat(),"selected":selected,
                  "manual_validation_objective":candidates[0]["validation_objective"],
                  "training_evaluations":training_calls,"validation_candidates":len(candidates),
                  "seconds":time.perf_counter()-start,"reserved_trajectories_evaluated":False,
                  "candidates":candidates}
        write_json(ART/"development.json",record)
        return record


def evaluate():
    protocol = read_protocol()
    development = selected_record()
    if (ART/"evaluation.json").exists():
        return json.loads((ART/"evaluation.json").read_text())
    with stage_lock("evaluation"):
        # This gate is written before the first reserved simulation, after selection.
        opened = ART/"reserved_evaluation_started.json"
        if opened.exists():
            raise RuntimeError("An interrupted reserved evaluation requires an explicit evidence review; no automatic rescore.")
        write_json(opened,{"opened_at_utc":datetime.now(timezone.utc).isoformat(),
                           "selection_sha256":digest((ART/"development.json").read_bytes()),
                           "protocol_sha256":PROTOCOL_SHA,"source_sha256":development["source"]["sha256"]})
        arms = {"Redesigned manual":MamdaniFLC(manual_parameters()),
                "Redesigned GA":MamdaniFLC(decode_genome(np.array(development["selected"]["genome"]))),
                "Balance only":None}
        metrics, rows = [], []
        for partition,scope in [("reserved_nominal","nominal"),("reserved_stress","stress")]:
            batch = batch_for(protocol,partition)
            for arm,controller in arms.items():
                room,commands = simulate(controller,batch)
                for i,scenario in enumerate(batch["scenarios"]):
                    last_change = max(scenario.get("preferred_step_hour",0.),scenario.get("outdoor_step_hour",0.))
                    measured = trace_metrics(batch["times"],batch["preferred"][i]-room[i],commands[i],last_change,protocol["criteria"])
                    metrics.append({"scope":scope,"scenario":scenario["name"],"controller":arm,
                        "tau_hours":float(batch["tau"][i]),"gain_c_per_hour":float(batch["gain"][i]),
                        "final_room_c":float(room[i,-1]),"final_target_c":float(batch["preferred"][i,-1]),**measured})
                    for j,t in enumerate(batch["times"]):
                        rows.append({"scope":scope,"scenario":scenario["name"],"controller":arm,
                            "time_hours":float(t),"room_c":float(room[i,j]),
                            "preferred_c":float(batch["preferred"][i,j]),"outdoor_c":float(batch["outdoor"][i,j]),
                            "error_c":float(batch["preferred"][i,j]-room[i,j]),
                            "command_percent":float(commands[i,j]) if j<len(commands[i]) else None})
        frame = pd.DataFrame(metrics)
        # Export the full comparison, including all failures and both predeclared stress cases.
        frame.to_csv(ART/"metrics.csv",index=False,float_format="%.12g")
        pd.DataFrame(rows).to_csv(ART/"traces.csv",index=False,float_format="%.12g")
        summary = {"protocol_sha256":PROTOCOL_SHA,"selection_sha256":digest((ART/"development.json").read_bytes()),
                   "evaluated_at_utc":datetime.now(timezone.utc).isoformat(),"selected":development["selected"],
                   "source":development["source"],"rows":len(frame),
                   "nominal_passes":{arm:int(frame[(frame.scope=="nominal")&(frame.controller==arm)].passed.sum()) for arm in arms},
                   "stress_passes":{arm:int(frame[(frame.scope=="stress")&(frame.controller==arm)].passed.sum()) for arm in arms},
                   "outputs":{n:digest((ART/n).read_bytes()) for n in ["metrics.csv","traces.csv"]}}
        write_json(ART/"evaluation.json",summary)
        return summary


def export():
    protocol = read_protocol()
    development = selected_record()
    result = json.loads((ART/"evaluation.json").read_text())
    for filename,expected in result["outputs"].items():
        assert digest((ART/filename).read_bytes())==expected
    TABLES.mkdir(exist_ok=True,parents=True)
    for filename,target in [("metrics.csv","plant_consistent_metrics.csv"),("traces.csv","plant_consistent_traces.csv")]:
        shutil.copyfile(ART/filename,TABLES/target)
    summary_rows=[]
    frame=pd.read_csv(ART/"metrics.csv")
    for scope in ["nominal","stress"]:
        for arm in protocol["arms"]:
            selected=frame[(frame.scope==scope)&(frame.controller==arm)]
            summary_rows.append({"scope":scope,"controller":arm,"scenarios":len(selected),
                "passed":int(selected.passed.sum()),"mean_tracking_rmse_c":selected.tracking_rmse_c.mean(),
                "mean_iae_c_hours":selected.iae_c_hours.mean(),
                "max_final_absolute_error_c":selected.final_absolute_error_c.max(),
                "max_last_window_error_c":selected.last_window_max_error_c.max(),
                "mean_effort_percent_hours":selected.effort_percent_hours.mean(),
                "mean_saturation_percent":selected.saturation_percent.mean()})
    pd.DataFrame(summary_rows).to_csv(TABLES/"plant_consistent_summary.csv",index=False,float_format="%.12g")
    parameters=decode_genome(np.array(development["selected"]["genome"]))
    geometry=[]
    for variable,original,tuned in [("error",manual_parameters().error_sets,parameters.error_sets),
                                    ("outdoor",manual_parameters().outdoor_sets,parameters.outdoor_sets),
                                    ("output",manual_parameters().output_sets,parameters.output_sets)]:
        for a,b in zip(original,tuned):
            geometry.append({"variable":variable,"membership":a.name,"manual_centre":a.centre,"manual_width":a.width,
                             "redesigned_ga_centre":b.centre,"redesigned_ga_width":b.width})
    pd.DataFrame(geometry).to_csv(TABLES/"plant_consistent_memberships.csv",index=False,float_format="%.12g")
    manifest={"protocol_sha256":PROTOCOL_SHA,"artifact_root":ART.relative_to(ROOT).as_posix(),
              "source_sha256":development["source"]["sha256"],
              "selection_sha256":digest((ART/"development.json").read_bytes()),
              "evaluation_sha256":digest((ART/"evaluation.json").read_bytes()),
              "files":[{"path":p.relative_to(ROOT).as_posix(),"sha256":digest(p.read_bytes())}
                       for p in sorted(TABLES.glob("plant_consistent_*.csv"))]}
    target=ROOT/"reports/task2_plant_consistent_provenance.json"
    target.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return summary_rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["probe","develop","evaluate","export"])
    args=parser.parse_args()
    output={"probe":probe,"develop":develop,"evaluate":evaluate,"export":export}[args.stage]()
    if args.stage=="develop":
        output={k:v for k,v in output.items() if k not in {"source","candidates"}}
    print(json.dumps(output,default=json_default,indent=2,allow_nan=False))
