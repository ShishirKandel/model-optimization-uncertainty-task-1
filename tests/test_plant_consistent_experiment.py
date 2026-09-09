"""Analytical and boundary contracts of the separate plant-consistent design."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from task2.config import manual_parameters
from task2.flc import MamdaniFLC

ROOT = Path(__file__).resolve().parents[1]

def module():
    spec=importlib.util.spec_from_file_location("plant_experiment",ROOT/"reports/tools/run_task2_plant_consistent.py")
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def test_nominal_balance_at_zero_error_and_feedback_is_not_deleted():
    m=module();f=MamdaniFLC(manual_parameters())
    for target,outdoor in [(22.,0.),(24.,9.),(22.,37.)]:
        u,status=m.supervised_command(f,target,target,outdoor)
        assert status=="automatic"
        assert u==pytest.approx(3.125*(target-outdoor),abs=1e-12)
        assert (outdoor-target)/8+4*u/100==pytest.approx(0.,abs=1e-12)
    recovery,_=m.supervised_command(f,22.,18.,0.)
    assert recovery>68.75

def test_fault_and_override_bypass_the_whole_supervisor():
    m=module();f=MamdaniFLC(manual_parameters())
    assert m.supervised_command(f,22.,np.nan,0.)==(0.,"sensor_fault")
    assert m.supervised_command(f,22.,22.,np.inf)==(0.,"sensor_fault")
    assert m.supervised_command(f,True,22.,0.)==(0.,"sensor_fault")
    assert m.supervised_command(f,22.,np.nan,np.inf,manual_override=150.)==(100.,"manual_override")
    assert m.supervised_command(f,22.,22.,0.,manual_override=np.nan)==(0.,"invalid_manual_override")
    normal,_=m.supervised_command(f,22.,22.,0.)
    assert normal==pytest.approx(68.75)

def test_success_gate_requires_the_whole_last_window():
    m=module();time=np.arange(0,8+1/12,1/12)
    error=np.zeros_like(time);error[-12]=0.6
    metrics=m.trace_metrics(time,error,np.zeros(len(time)-1),0.,m.read_protocol()["criteria"])
    assert metrics["final_absolute_error_c"]==0.
    assert metrics["last_window_max_error_c"]==0.6
    assert metrics["passed"] is False


def test_two_batched_rooms_match_independent_simulations():
    m=module();protocol=m.read_protocol();f=MamdaniFLC(manual_parameters())
    protocol={**protocol,"training":protocol["training"][:2]}
    joint_room,joint_command=m.simulate(f,m.batch_for(protocol,"training"))
    for i,scenario in enumerate(protocol["training"]):
        solo={**protocol,"training":[scenario]}
        room,command=m.simulate(f,m.batch_for(solo,"training"))
        np.testing.assert_allclose(joint_room[i],room[0],rtol=0,atol=1e-12)
        np.testing.assert_allclose(joint_command[i],command[0],rtol=0,atol=1e-12)
