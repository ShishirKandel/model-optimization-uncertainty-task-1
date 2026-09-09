"""Reproducible command registry for the installed ``task2`` package."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
from types import MappingProxyType
import zipfile

import matplotlib.pyplot as plt
import numpy as np

from task2.artifacts import (
    ArtifactRun,
    canonical_json_bytes,
    canonical_json_sha256,
    publish_json_once,
    sha256_bytes,
    sha256_file,
)
from task2.cec2005 import CEC_SUPPORT_SHA256, cec_function, cec_source_audit
from task2.config import DEFAULT_CONFIG_PATH, canonical_config_hash, load_task2_config, manual_parameters
from task2.demo import DemoPresenter
from task2.flc import MamdaniFLC
from task2.flc_genome import (
    GENOME_LENGTH,
    decode_genome,
    encode_parameters,
    first_order_sugeno_gene_count,
    genome_bounds,
    repair_genome,
    rule_table_sha256,
    zero_order_sugeno_gene_count,
)
from task2.flc_optimisation import run_flc_optimisation, run_flc_probe, verify_flc_selection
from task2.experiments import (
    cec_experiment_source_manifest,
    generate_cec_probe,
    run_cec_matrix,
)
from task2.genetic import GAConfig, real_coded_ga
from task2.plots import (
    control_surface,
    figure_png_bytes,
    monotonicity_diagnostics,
    plot_control_surface,
    plot_flc_architecture,
    plot_memberships,
    plot_rule_activation_cases,
    plot_simulation_trace,
)
from task2.reference_data import (
    generate_reference_data,
    reference_frame_sha256,
    split_reference_data,
)
from task2.simulation import scenario_catalogue, simulate_room


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_ROOT = REPO_ROOT / 'artifacts' / 'task2'
STAGE01_CHECKPOINT = Path('checkpoints') / 'stage01-foundations.json'
STAGE01_SOURCE_PATHS = (
    'pyproject.toml',
    'requirements.txt',
    'requirements.lock.txt',
    'src/task2/__init__.py',
    'src/task2/artifacts.py',
    'src/task2/cec2005.py',
    'src/task2/cli.py',
    'src/task2/config.py',
    'src/task2/contracts.py',
    'src/task2/demo.py',
    'src/task2/flc.py',
    'src/task2/flc_genome.py',
    'src/task2/genetic.py',
    'src/task2/membership.py',
    'src/task2/plots.py',
    'src/task2/reference_data.py',
    'src/task2/safety.py',
    'src/task2/simulation.py',
    'tests/task2/test_artifacts.py',
    'tests/task2/test_cec2005.py',
    'tests/task2/test_config.py',
    'tests/task2/test_demo.py',
    'tests/task2/test_flc.py',
    'tests/task2/test_flc_genome.py',
    'tests/task2/test_genetic.py',
    'tests/task2/test_membership.py',
    'tests/task2/test_reference_data.py',
    'tests/task2/test_safety.py',
    'tests/task2/test_simulation.py',
    'tests/task2/test_stage01.py',
)
STAGE01_PAYLOAD_PATHS = (
    'manifest.json',
    'source_manifest.json',
    'pytest.log',
    'pytest_summary.json',
    'part1/flc_architecture.png',
    'part1/manual_memberships.png',
    'part1/rule_table.csv',
    'part1/rule_activations.json',
    'part1/rule_activations.png',
    'part1/manual_control_surface.npz',
    'part1/manual_control_surface.png',
    'part1/cold_start_trace.csv',
    'part1/cold_start_trace.png',
    'part1/demo_snapshot.png',
    'part2/reference_split_manifest.json',
    'part2/genome_contract.json',
    'part2/ga_probe.json',
    'part3/cec_source_audit.json',
    'part3/cec_function_checks.json',
)
STAGE01_ANCHORS = (
    ('strong_cooling', -8.0, 40.0),
    ('strong_heating', 8.0, -10.0),
    ('neutral', 0.0, 15.0),
    ('cold_weather_light_heating', 0.0, -10.0),
    ('hot_weather_light_cooling', 0.0, 40.0),
)


@dataclass(frozen=True, slots=True)
class Stage01Bundle:
    run_id: str
    identity: Mapping[str, str]
    payloads: Mapping[str, bytes]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'identity', MappingProxyType(dict(sorted(self.identity.items()))))
        object.__setattr__(self, 'payloads', MappingProxyType(dict(sorted(self.payloads.items()))))


@dataclass(frozen=True, slots=True)
class Stage01BuildResult:
    run_id: str
    identity: Mapping[str, str]
    final_path: Path
    checkpoint_path: Path
    created: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, 'identity', MappingProxyType(dict(sorted(self.identity.items()))))


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, list):
        return [_thaw(item) for item in value]
    return value


def _load_json_bytes(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'{label} must be valid UTF-8 JSON') from exc
    if not isinstance(value, dict):
        raise ValueError(f'{label} must contain a JSON object')
    return value


def _source_manifest(repo_root: Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files: dict[str, dict[str, int | str]] = {}
    for relative in STAGE01_SOURCE_PATHS:
        path = root / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(f'Stage 01 source file is missing: {relative}')
        files[relative] = {
            'sha256': sha256_file(path),
            'size': path.stat().st_size,
        }
    inventory = {
        'schema_version': 1,
        'inventory': 'task2-stage01-authored-source',
        'paths': list(STAGE01_SOURCE_PATHS),
        'files': files,
    }
    return {**inventory, 'source_sha256': canonical_json_sha256(inventory)}


def _validate_pytest_evidence(
    pytest_log: bytes,
    pytest_summary: Mapping[str, Any],
) -> tuple[bytes, dict[str, Any]]:
    if not isinstance(pytest_log, bytes) or not pytest_log:
        raise ValueError('pytest log must be non-empty bytes')
    summary = dict(pytest_summary)
    expected = {
        'schema_version',
        'command',
        'exit_code',
        'collected',
        'passed',
        'failed',
        'errors',
        'skipped',
        'log_sha256',
    }
    if set(summary) != expected:
        raise ValueError('pytest summary has missing or unexpected fields')
    if summary['schema_version'] != 1:
        raise ValueError('pytest summary schema is unsupported')
    if summary['command'] != ['python', '-m', 'pytest', 'tests/task2', '-q']:
        raise ValueError('pytest summary command is not the frozen Task 2 gate')
    counts = ('exit_code', 'collected', 'passed', 'failed', 'errors', 'skipped')
    if any(isinstance(summary[name], bool) or not isinstance(summary[name], int) for name in counts):
        raise ValueError('pytest summary counts must be integers')
    if summary['collected'] <= 0:
        raise ValueError('pytest collected test count must be positive')
    if any(summary[name] < 0 for name in ('passed', 'failed', 'errors', 'skipped')):
        raise ValueError('pytest summary counts cannot be negative')
    if summary['passed'] + summary['failed'] + summary['errors'] + summary['skipped'] != summary['collected']:
        raise ValueError('pytest summary collected count disagrees with outcomes')
    if summary['exit_code'] != 0 or summary['failed'] != 0 or summary['errors'] != 0:
        raise ValueError('pytest evidence reports a failed or missing test gate')
    if summary['passed'] <= 0:
        raise ValueError('pytest evidence must contain at least one passed test')
    observed_hash = sha256_bytes(pytest_log)
    if summary['log_sha256'] != observed_hash:
        raise ValueError('pytest summary log hash disagrees with pytest.log')
    return pytest_log, summary


def _normalize_pytest_output(stdout: str, stderr: str) -> bytes:
    combined = stdout.replace('\r\n', '\n').replace('\r', '\n')
    if stderr.strip():
        combined += '\n[stderr]\n' + stderr.replace('\r\n', '\n').replace('\r', '\n')
    combined = re.sub(r' in [0-9]+(?:\.[0-9]+)?s(?=\n|$)', '', combined)
    return (combined.rstrip() + '\n').encode('utf-8')


def run_task2_tests(repo_root: str | Path = REPO_ROOT) -> tuple[bytes, dict[str, Any]]:
    root = Path(repo_root).resolve()
    command = [sys.executable, '-m', 'pytest', 'tests/task2', '-q', '--disable-warnings']
    completed = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        check=False,
    )
    pytest_log = _normalize_pytest_output(completed.stdout, completed.stderr)
    text = pytest_log.decode('utf-8')
    def count(label: str) -> int:
        matches = re.findall(rf'([0-9]+) {label}', text)
        return int(matches[-1]) if matches else 0
    passed = count('passed')
    failed = count('failed')
    errors = count('errors?')
    skipped = count('skipped')
    summary = {
        'schema_version': 1,
        'command': ['python', '-m', 'pytest', 'tests/task2', '-q'],
        'exit_code': completed.returncode,
        'collected': passed + failed + errors + skipped,
        'passed': passed,
        'failed': failed,
        'errors': errors,
        'skipped': skipped,
        'log_sha256': sha256_bytes(pytest_log),
    }
    return _validate_pytest_evidence(pytest_log, summary)


def _npy_bytes(value: np.ndarray) -> bytes:
    stream = BytesIO()
    np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    return stream.getvalue()


def _deterministic_npz(arrays: Mapping[str, np.ndarray]) -> bytes:
    stream = BytesIO()
    with zipfile.ZipFile(stream, mode='w') as archive:
        for name in sorted(arrays):
            if not name or '/' in name or '\\' in name:
                raise ValueError('NPZ array names must be simple path components')
            info = zipfile.ZipInfo(f'{name}.npy', date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o600 << 16
            archive.writestr(
                info,
                _npy_bytes(np.asarray(arrays[name])),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    return stream.getvalue()


def _render_figure(figure: plt.Figure) -> bytes:
    try:
        return figure_png_bytes(figure)
    finally:
        plt.close(figure)


def _stage01_context(repo_root: str | Path) -> tuple[Any, MamdaniFLC, Any, Any, dict[str, Any], dict[str, str]]:
    root = Path(repo_root).resolve()
    config = load_task2_config(root / 'configs' / 'task2.yaml')
    controller = MamdaniFLC(manual_parameters(config))
    reference_frame = generate_reference_data(
        config.reference_data.count,
        config.seeds.lhs_stream[0],
    )
    reference_split = split_reference_data(reference_frame, config.seeds.split_stream[0])
    source_manifest = _source_manifest(root)
    identity = {
        'config_sha256': canonical_config_hash(config),
        'source_sha256': str(source_manifest['source_sha256']),
        'input_sha256': reference_frame_sha256(reference_frame),
        'cec_support_sha256': CEC_SUPPORT_SHA256,
    }
    return config, controller, reference_frame, reference_split, source_manifest, identity


def _rule_table_csv(controller: MamdaniFLC) -> bytes:
    parameters = controller.parameters
    stream = StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['error_set', *[item.name for item in parameters.outdoor_sets]])
    for error_set, row in zip(parameters.error_sets, parameters.rule_table, strict=True):
        writer.writerow(
            [error_set.name, *[parameters.output_sets[index].name for index in row]]
        )
    return stream.getvalue().encode('utf-8')


def _rule_activation_evidence(
    controller: MamdaniFLC,
) -> tuple[dict[str, Any], dict[str, Any]]:
    explanations: dict[str, Any] = {}
    cases: dict[str, Any] = {}
    for name, error, outdoor in STAGE01_ANCHORS:
        explanation = controller.explain(error, outdoor)
        explanations[name] = explanation
        active_rules = [
            {
                'index': activation.index,
                'error_set': activation.error_set,
                'outdoor_set': activation.outdoor_set,
                'consequent': activation.consequent,
                'strength': activation.strength,
            }
            for activation in explanation.rule_activations
            if activation.strength > 0.0
        ]
        cases[name] = {
            'error': error,
            'outdoor': outdoor,
            'command': explanation.command,
            'status': explanation.status.value,
            'active_rules': active_rules,
            'all_rule_strengths': [
                activation.strength for activation in explanation.rule_activations
            ],
            'consequent_strengths': explanation.consequent_strengths.tolist(),
        }
    return {'schema_version': 1, 'cases': cases}, explanations


def _surface_evidence(
    config: Any,
    controller: MamdaniFLC,
) -> tuple[bytes, bytes, dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {
        'minimum_error_slope_threshold': np.asarray(
            config.diagnostics.minimum_error_slope,
            dtype=np.float64,
        ),
        'maximum_outdoor_slope_threshold': np.asarray(
            config.diagnostics.maximum_outdoor_slope,
            dtype=np.float64,
        ),
    }
    diagnostics_by_resolution: dict[str, Any] = {}
    display: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for points in (41, 101):
        error_grid = np.linspace(*controller.parameters.error_universe, points, dtype=np.float64)
        outdoor_grid = np.linspace(*controller.parameters.outdoor_universe, points, dtype=np.float64)
        surface = control_surface(controller, error_grid, outdoor_grid)
        diagnostics = monotonicity_diagnostics(
            surface,
            error_grid,
            outdoor_grid,
            minimum_error_slope=config.diagnostics.minimum_error_slope,
            maximum_outdoor_slope=config.diagnostics.maximum_outdoor_slope,
        )
        arrays[f'error_grid_{points}'] = error_grid
        arrays[f'outdoor_grid_{points}'] = outdoor_grid
        arrays[f'surface_{points}'] = surface
        for name, value in diagnostics.items():
            arrays[f'{name}_{points}'] = np.asarray(value)
        diagnostics_by_resolution[str(points)] = dict(diagnostics)
        if points == 41:
            display = surface, error_grid, outdoor_grid
    assert display is not None
    surface, error_grid, outdoor_grid = display
    return (
        _deterministic_npz(arrays),
        _render_figure(plot_control_surface(surface, error_grid, outdoor_grid)),
        diagnostics_by_resolution,
    )


def _simulation_trace_csv(trace: Any) -> bytes:
    stream = StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(
        [
            'step',
            'time_hours',
            'room_temperature',
            'next_room_temperature',
            'preferred_temperature',
            'outdoor_temperature',
            'error',
            'command',
            'status',
        ]
    )
    for index, command in enumerate(trace.command):
        writer.writerow(
            [
                index,
                format(float(trace.time_hours[index]), '.12g'),
                format(float(trace.room_temperature[index]), '.12g'),
                format(float(trace.room_temperature[index + 1]), '.12g'),
                format(float(trace.preferred_temperature[index]), '.12g'),
                format(float(trace.outdoor_temperature[index]), '.12g'),
                format(float(trace.error[index]), '.12g'),
                format(float(command), '.12g'),
                trace.status[index].value,
            ]
        )
    return stream.getvalue().encode('utf-8')


def _genome_contract(controller: MamdaniFLC) -> dict[str, Any]:
    parameters = controller.parameters
    encoded = encode_parameters(parameters)
    repaired = repair_genome(encoded, template=parameters)
    repaired_twice = repair_genome(repaired, template=parameters)
    decoded = decode_genome(encoded, template=parameters)
    bounds = genome_bounds(parameters)
    return {
        'schema_version': 1,
        'representation': 'centre_width_pairs_memberships_only',
        'mamdani_gene_count': GENOME_LENGTH,
        'zero_order_sugeno_gene_count': zero_order_sugeno_gene_count(
            input_memberships=8,
            rules=15,
        ),
        'first_order_sugeno_gene_count': first_order_sugeno_gene_count(
            input_memberships=8,
            rules=15,
            inputs=2,
        ),
        'partition_gene_counts': {'error': 10, 'outdoor': 6, 'output': 14},
        'rule_table_outside_genome': decoded.rule_table == parameters.rule_table,
        'rule_table_sha256': rule_table_sha256(parameters),
        'roundtrip_exact': bool(np.array_equal(encode_parameters(decoded), encoded)),
        'repair_idempotent': bool(np.array_equal(repaired, repaired_twice)),
        'repair_maximum_absolute_change': float(np.max(np.abs(repaired - encoded))),
        'manual_genome_sha256': sha256_bytes(np.ascontiguousarray(encoded).tobytes()),
        'repaired_genome_sha256': sha256_bytes(np.ascontiguousarray(repaired).tobytes()),
        'bounds_sha256': sha256_bytes(np.ascontiguousarray(bounds).tobytes()),
        'bounds': bounds.tolist(),
    }


def _ga_probe(seed: int) -> dict[str, Any]:
    settings = GAConfig(
        population_size=20,
        generations=12,
        elite_count=2,
        tournament_size=3,
        crossover_probability=0.9,
        crossover_eta=15.0,
        mutation_probability=0.5,
        mutation_eta=20.0,
    )
    bounds = np.asarray([[-5.0, 5.0], [-5.0, 5.0]], dtype=np.float64)
    seed_sequence = [int(seed), 99]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed_sequence)))

    def sphere(population: np.ndarray) -> np.ndarray:
        return np.sum(np.square(population), axis=1)

    result = real_coded_ga(sphere, bounds, settings, rng)
    return {
        'schema_version': 1,
        'algorithm': 'real_coded_ga_sbx_polynomial_mutation_elitism',
        'objective': 'sphere_sum_of_squares',
        'sense': 'minimize',
        'dimensions': 2,
        'seed_sequence': seed_sequence,
        'settings': {
            'population_size': settings.population_size,
            'generations': settings.generations,
            'elite_count': settings.elite_count,
            'tournament_size': settings.tournament_size,
            'crossover_probability': settings.crossover_probability,
            'crossover_eta': settings.crossover_eta,
            'mutation_probability': settings.mutation_probability,
            'mutation_eta': settings.mutation_eta,
        },
        'initial_best_fitness': result.initial_best_fitness,
        'best_fitness': result.best_fitness,
        'improvement': result.initial_best_fitness - result.best_fitness,
        'evaluations': result.evaluations,
        'best_genome': result.best_genome.tolist(),
        'history': result.history.tolist(),
        'history_sha256': sha256_bytes(np.ascontiguousarray(result.history).tobytes()),
    }


def _cec_evidence(repo_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    data_dir = repo_root / 'data' / 'raw' / 'cec2005'
    audit = {
        'schema_version': 1,
        'cec_support_sha256': CEC_SUPPORT_SHA256,
        **cec_source_audit(data_dir=data_dir),
    }
    checks: dict[str, Any] = {}
    for name in ('f6', 'f9'):
        for dimension in (2, 10):
            function = cec_function(name, dimension, data_dir=data_dir)
            optimum = function.optimum
            optimum_value = float(function.evaluate(optimum[None, :])[0])
            offset = optimum.copy()
            offset[0] += 1.0
            offset_value = float(function.evaluate(offset[None, :])[0])
            expected_delta = 901.0 if name == 'f6' else 1.0
            checks[f'{name}_d{dimension}'] = {
                'function': name,
                'dimension': dimension,
                'bounds': list(function.bounds),
                'bias': function.bias,
                'support_filename': function.support_filename,
                'support_sha256': function.support_sha256,
                'max_evaluations': function.max_evaluations,
                'optimum_value': optimum_value,
                'optimum_error': abs(optimum_value - function.bias),
                'offset_value': offset_value,
                'offset_delta': offset_value - optimum_value,
                'expected_offset_delta': expected_delta,
                'formula_discriminator_passed': bool(
                    np.isclose(offset_value - optimum_value, expected_delta, rtol=0.0, atol=1e-10)
                ),
            }
    return audit, {'schema_version': 1, 'checks': checks}


def _demo_snapshot_bytes(controller: MamdaniFLC) -> bytes:
    with tempfile.TemporaryDirectory(prefix='task2-stage01-demo-') as directory:
        destination = Path(directory) / 'demo_snapshot.png'
        DemoPresenter(controller).save_snapshot(
            destination,
            error=-7.0,
            outdoor=35.0,
            manual_override=None,
        )
        return destination.read_bytes()


def create_stage01_bundle(
    *,
    repo_root: str | Path = REPO_ROOT,
    pytest_log: bytes,
    pytest_summary: Mapping[str, Any],
) -> Stage01Bundle:
    '''Create the complete deterministic Stage 01 payload without publishing it.'''

    plt.switch_backend('Agg')
    root = Path(repo_root).resolve()
    verified_log, verified_summary = _validate_pytest_evidence(pytest_log, pytest_summary)
    config, controller, _, reference_split, source_manifest, identity = _stage01_context(root)
    activation_payload, explanations = _rule_activation_evidence(controller)
    surface_npz, surface_png, surface_diagnostics = _surface_evidence(config, controller)
    cold_trace = simulate_room(
        controller,
        scenario_catalogue(config.simulation)['cold-start'],
        config.simulation,
    )
    cec_audit, cec_checks = _cec_evidence(root)
    payloads: dict[str, bytes] = {
        'source_manifest.json': canonical_json_bytes(source_manifest),
        'pytest.log': verified_log,
        'pytest_summary.json': canonical_json_bytes(verified_summary),
        'part1/flc_architecture.png': _render_figure(plot_flc_architecture()),
        'part1/manual_memberships.png': _render_figure(
            plot_memberships(controller.parameters)
        ),
        'part1/rule_table.csv': _rule_table_csv(controller),
        'part1/rule_activations.json': canonical_json_bytes(activation_payload),
        'part1/rule_activations.png': _render_figure(
            plot_rule_activation_cases(explanations)
        ),
        'part1/manual_control_surface.npz': surface_npz,
        'part1/manual_control_surface.png': surface_png,
        'part1/cold_start_trace.csv': _simulation_trace_csv(cold_trace),
        'part1/cold_start_trace.png': _render_figure(plot_simulation_trace(cold_trace)),
        'part1/demo_snapshot.png': _demo_snapshot_bytes(controller),
        'part2/reference_split_manifest.json': canonical_json_bytes(
            _thaw(reference_split.manifest)
        ),
        'part2/genome_contract.json': canonical_json_bytes(_genome_contract(controller)),
        'part2/ga_probe.json': canonical_json_bytes(_ga_probe(config.seeds.flc_ga[0])),
        'part3/cec_source_audit.json': canonical_json_bytes(cec_audit),
        'part3/cec_function_checks.json': canonical_json_bytes(cec_checks),
    }
    run_id = f'stage01-{canonical_json_sha256(identity)[:16]}'
    root_manifest = {
        'schema_version': 1,
        'stage': 'task2-stage01-foundations',
        'run_id': run_id,
        'identity': identity,
        'identity_sha256': canonical_json_sha256(identity),
        'required_payloads': list(STAGE01_PAYLOAD_PATHS),
        'behavioral_anchors': [name for name, _, _ in STAGE01_ANCHORS],
        'surface_resolutions': [41, 101],
        'surface_diagnostics': surface_diagnostics,
        'demo_producer': 'task2.demo.DemoPresenter.save_snapshot',
        'files': {
            name: {'sha256': sha256_bytes(payload), 'size': len(payload)}
            for name, payload in sorted(payloads.items())
        },
    }
    payloads['manifest.json'] = canonical_json_bytes(root_manifest)
    validate_stage01_payloads(payloads, identity)
    return Stage01Bundle(run_id=run_id, identity=identity, payloads=payloads)


def _validated_identity(identity: Mapping[str, str]) -> dict[str, str]:
    expected = {
        'config_sha256',
        'source_sha256',
        'input_sha256',
        'cec_support_sha256',
    }
    result = dict(identity)
    if set(result) != expected:
        raise ValueError('Stage 01 identity must contain exactly four frozen hashes')
    if any(
        not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None
        for value in result.values()
    ):
        raise ValueError('Stage 01 identity values must be lowercase SHA-256 hashes')
    return dict(sorted(result.items()))


def _canonical_json_payload(payload: bytes, label: str) -> dict[str, Any]:
    value = _load_json_bytes(payload, label)
    if canonical_json_bytes(value) != payload:
        raise ValueError(f'{label} must use canonical deterministic JSON bytes')
    return value


def _validate_nonblank_png(payload: bytes, label: str) -> dict[str, int | float]:
    if not payload.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError(f'{label} must be a PNG image')
    try:
        image = np.asarray(plt.imread(BytesIO(payload), format='png'), dtype=np.float64)
    except Exception as exc:
        raise ValueError(f'{label} must be a readable PNG image') from exc
    if image.ndim not in {2, 3} or image.shape[0] < 32 or image.shape[1] < 32:
        raise ValueError(f'{label} has an invalid or undersized image canvas')
    visible = image if image.ndim == 2 else image[..., : min(3, image.shape[2])]
    contrast = float(np.max(visible) - np.min(visible))
    if not np.isfinite(visible).all() or contrast <= 1e-3:
        raise ValueError(f'{label} is blank')
    return {'height': int(image.shape[0]), 'width': int(image.shape[1]), 'contrast': contrast}


def _validate_rule_evidence(payloads: Mapping[str, bytes]) -> dict[str, Any]:
    try:
        table = list(
            csv.reader(StringIO(payloads['part1/rule_table.csv'].decode('utf-8')))
        )
    except UnicodeDecodeError as exc:
        raise ValueError('rule table CSV must be UTF-8') from exc
    if len(table) != 6 or any(len(row) != 4 for row in table):
        raise ValueError('rule table must contain one header and exactly 15 complete rules')
    if table[0][0] != 'error_set' or len(set(table[0][1:])) != 3:
        raise ValueError('rule table outdoor semantic names are invalid')
    if len({row[0] for row in table[1:]}) != 5:
        raise ValueError('rule table error semantic names are invalid')
    permitted = {
        'strong_cooling',
        'medium_cooling',
        'light_cooling',
        'off',
        'light_heating',
        'medium_heating',
        'strong_heating',
    }
    if any(value not in permitted for row in table[1:] for value in row[1:]):
        raise ValueError('rule table contains an unknown consequent semantic name')
    rule_lookup = {
        (row[0], outdoor): consequent
        for row in table[1:]
        for outdoor, consequent in zip(table[0][1:], row[1:], strict=True)
    }
    evidence = _canonical_json_payload(
        payloads['part1/rule_activations.json'],
        'rule activations',
    )
    if set(evidence) != {'schema_version', 'cases'} or evidence['schema_version'] != 1:
        raise ValueError('rule activation evidence schema is invalid')
    cases = evidence['cases']
    expected_inputs = {
        name: (error, outdoor) for name, error, outdoor in STAGE01_ANCHORS
    }
    if not isinstance(cases, dict) or set(cases) != set(expected_inputs):
        raise ValueError('rule activation anchor cases are missing or unexpected')
    for name, (error, outdoor) in expected_inputs.items():
        case = cases[name]
        expected_fields = {
            'error',
            'outdoor',
            'command',
            'status',
            'active_rules',
            'all_rule_strengths',
            'consequent_strengths',
        }
        if not isinstance(case, dict) or set(case) != expected_fields:
            raise ValueError(f'rule activation anchor {name} has incomplete fields')
        if case['error'] != error or case['outdoor'] != outdoor:
            raise ValueError(f'rule activation anchor {name} inputs disagree')
        strengths = np.asarray(case['all_rule_strengths'], dtype=np.float64)
        consequents = np.asarray(case['consequent_strengths'], dtype=np.float64)
        if (
            strengths.shape != (15,)
            or consequents.shape != (7,)
            or not np.isfinite(strengths).all()
            or not np.isfinite(consequents).all()
            or np.any(strengths < 0.0)
            or np.any(strengths > 1.0)
        ):
            raise ValueError(f'rule activation anchor {name} strengths are invalid')
        if case['status'] != 'automatic' or not case['active_rules']:
            raise ValueError(f'rule activation anchor {name} has no active rule')
        for active in case['active_rules']:
            fields = {'index', 'error_set', 'outdoor_set', 'consequent', 'strength'}
            if not isinstance(active, dict) or set(active) != fields:
                raise ValueError(f'rule activation anchor {name} active rule is incomplete')
            expected_consequent = rule_lookup.get(
                (active['error_set'], active['outdoor_set'])
            )
            if expected_consequent != active['consequent'] or not 0.0 < active['strength'] <= 1.0:
                raise ValueError(f'rule activation anchor {name} disagrees with the rule table')
    commands = {name: float(cases[name]['command']) for name in cases}
    if (
        commands['strong_cooling'] >= 0.0
        or commands['strong_heating'] <= 0.0
        or abs(commands['neutral']) > 1e-9
        or commands['cold_weather_light_heating'] <= 0.0
        or commands['hot_weather_light_cooling'] >= 0.0
    ):
        raise ValueError('rule activation anchor commands violate the named behaviors')
    return evidence


def _validate_surface_evidence(payload: bytes) -> dict[str, Any]:
    expected_keys = {
        'minimum_error_slope_threshold',
        'maximum_outdoor_slope_threshold',
    }
    for points in (41, 101):
        expected_keys.update(
            {
                f'error_grid_{points}',
                f'outdoor_grid_{points}',
                f'surface_{points}',
                f'minimum_error_slope_{points}',
                f'maximum_outdoor_slope_{points}',
                f'root_mean_square_curvature_{points}',
                f'feasible_{points}',
            }
        )
    try:
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            if set(archive.files) != expected_keys:
                raise ValueError('control-surface NPZ fields are incomplete or unexpected')
            arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('control-surface NPZ must be a readable deterministic archive') from exc
    minimum_threshold = float(arrays['minimum_error_slope_threshold'])
    maximum_threshold = float(arrays['maximum_outdoor_slope_threshold'])
    if not np.isfinite((minimum_threshold, maximum_threshold)).all():
        raise ValueError('control-surface thresholds must be finite')
    result: dict[str, Any] = {}
    for points in (41, 101):
        error_grid = np.asarray(arrays[f'error_grid_{points}'], dtype=np.float64)
        outdoor_grid = np.asarray(arrays[f'outdoor_grid_{points}'], dtype=np.float64)
        surface = np.asarray(arrays[f'surface_{points}'], dtype=np.float64)
        if (
            error_grid.shape != (points,)
            or outdoor_grid.shape != (points,)
            or surface.shape != (points, points)
            or not np.isfinite(surface).all()
            or not np.array_equal(error_grid[[0, -1]], np.asarray([-8.0, 8.0]))
            or not np.array_equal(outdoor_grid[[0, -1]], np.asarray([-10.0, 40.0]))
            or np.any(np.diff(error_grid) <= 0.0)
            or np.any(np.diff(outdoor_grid) <= 0.0)
            or np.any(surface < -100.0 - 1e-10)
            or np.any(surface > 100.0 + 1e-10)
        ):
            raise ValueError(f'control-surface {points}x{points} arrays are invalid')
        observed = monotonicity_diagnostics(
            surface,
            error_grid,
            outdoor_grid,
            minimum_error_slope=minimum_threshold,
            maximum_outdoor_slope=maximum_threshold,
        )
        for name in (
            'minimum_error_slope',
            'maximum_outdoor_slope',
            'root_mean_square_curvature',
        ):
            stored = float(arrays[f'{name}_{points}'])
            if not np.isclose(stored, observed[name], rtol=0.0, atol=1e-12):
                raise ValueError(f'control-surface {points}x{points} diagnostic {name} disagrees')
        feasible = bool(arrays[f'feasible_{points}'].item())
        if feasible is not True or feasible != observed['feasible']:
            raise ValueError(f'control-surface {points}x{points} safety gate is infeasible')
        result[str(points)] = dict(observed)
    return result


def _validate_trace(payload: bytes) -> dict[str, Any]:
    try:
        reader = csv.DictReader(StringIO(payload.decode('utf-8')))
        rows = list(reader)
    except UnicodeDecodeError as exc:
        raise ValueError('cold-start trace CSV must be UTF-8') from exc
    expected_header = [
        'step',
        'time_hours',
        'room_temperature',
        'next_room_temperature',
        'preferred_temperature',
        'outdoor_temperature',
        'error',
        'command',
        'status',
    ]
    if reader.fieldnames != expected_header or len(rows) != 48:
        raise ValueError('cold-start trace must contain the exact 48-step closed-loop schema')
    numeric_names = expected_header[1:-1]
    numeric_rows: list[dict[str, float]] = []
    for expected_step, row in enumerate(rows):
        try:
            step = int(row['step'])
            numeric = {name: float(row[name]) for name in numeric_names}
        except (TypeError, ValueError) as exc:
            raise ValueError('cold-start trace contains an invalid numeric field') from exc
        if step != expected_step or not np.isfinite(list(numeric.values())).all():
            raise ValueError('cold-start trace step order or numerical values are invalid')
        if row['status'] != 'automatic' or not -100.0 <= numeric['command'] <= 100.0:
            raise ValueError('cold-start trace contains an invalid controller state')
        numeric_rows.append(numeric)
    for left, right in zip(numeric_rows, numeric_rows[1:], strict=False):
        if not np.isclose(
            left['next_room_temperature'],
            right['room_temperature'],
            rtol=0.0,
            atol=1e-11,
        ):
            raise ValueError('cold-start trace does not form a continuous state trajectory')
    commands = np.asarray([row['command'] for row in numeric_rows], dtype=np.float64)
    if np.max(np.abs(commands)) <= 1e-6:
        raise ValueError('cold-start trace is vacuous because every command is zero')
    return {
        'steps': len(rows),
        'initial_room_temperature': numeric_rows[0]['room_temperature'],
        'final_room_temperature': numeric_rows[-1]['next_room_temperature'],
        'maximum_absolute_command': float(np.max(np.abs(commands))),
    }


def _validate_source_manifest(
    payload: bytes,
    identity: Mapping[str, str],
) -> dict[str, Any]:
    source = _canonical_json_payload(payload, 'source manifest')
    expected = {
        'schema_version',
        'inventory',
        'paths',
        'files',
        'source_sha256',
    }
    if set(source) != expected or source['schema_version'] != 1:
        raise ValueError('source manifest schema is invalid')
    paths = source['paths']
    files = source['files']
    if (
        source['inventory'] != 'task2-stage01-authored-source'
        or not isinstance(paths, list)
        or not paths
        or any(not isinstance(path, str) or not path for path in paths)
        or len(paths) != len(set(paths))
        or not isinstance(files, dict)
        or set(files) != set(paths)
    ):
        raise ValueError('source manifest inventory is incomplete')
    for relative, metadata in files.items():
        if (
            not isinstance(metadata, dict)
            or set(metadata) != {'sha256', 'size'}
            or re.fullmatch(r'[0-9a-f]{64}', str(metadata['sha256'])) is None
            or isinstance(metadata['size'], bool)
            or not isinstance(metadata['size'], int)
            or metadata['size'] <= 0
        ):
            raise ValueError(f'source manifest metadata is invalid for {relative}')
    inventory = {name: source[name] for name in ('schema_version', 'inventory', 'paths', 'files')}
    observed_hash = canonical_json_sha256(inventory)
    if source['source_sha256'] != observed_hash or identity['source_sha256'] != observed_hash:
        raise ValueError('source manifest and Stage 01 identity disagree')
    return source


def _validate_reference_manifest(
    payload: bytes,
    identity: Mapping[str, str],
) -> dict[str, Any]:
    manifest = _canonical_json_payload(payload, 'reference split manifest')
    expected = {
        'schema_version',
        'source_type',
        'dataset_sha256',
        'seed_sequence',
        'split_sha256',
        'partitions',
    }
    if set(manifest) != expected or manifest['schema_version'] != 1:
        raise ValueError('reference split manifest schema is invalid')
    if (
        manifest['source_type'] != 'synthetic_expert_policy'
        or manifest['dataset_sha256'] != identity['input_sha256']
        or not isinstance(manifest['seed_sequence'], list)
        or len(manifest['seed_sequence']) != 2
    ):
        raise ValueError('reference split manifest and input identity disagree')
    partitions = manifest['partitions']
    required_counts = {'train': 720, 'validation': 240, 'test': 240}
    if not isinstance(partitions, dict) or set(partitions) != set(required_counts):
        raise ValueError('reference split partitions are incomplete')
    for name, count in required_counts.items():
        metadata = partitions[name]
        if (
            not isinstance(metadata, dict)
            or set(metadata) != {'count', 'sample_ids_sha256', 'frame_sha256'}
            or metadata['count'] != count
            or re.fullmatch(r'[0-9a-f]{64}', str(metadata['sample_ids_sha256'])) is None
            or re.fullmatch(r'[0-9a-f]{64}', str(metadata['frame_sha256'])) is None
        ):
            raise ValueError(f'reference split partition {name} is invalid')
    split_payload = {
        'dataset_sha256': manifest['dataset_sha256'],
        'seed_sequence': manifest['seed_sequence'],
        'partitions': partitions,
    }
    observed_split_hash = hashlib.sha256(
        json.dumps(split_payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    if manifest['split_sha256'] != observed_split_hash:
        raise ValueError('reference split manifest hash disagrees with its partitions')
    return manifest


def _validate_genome_contract(payload: bytes) -> dict[str, Any]:
    contract = _canonical_json_payload(payload, 'genome contract')
    expected = {
        'schema_version',
        'representation',
        'mamdani_gene_count',
        'zero_order_sugeno_gene_count',
        'first_order_sugeno_gene_count',
        'partition_gene_counts',
        'rule_table_outside_genome',
        'rule_table_sha256',
        'roundtrip_exact',
        'repair_idempotent',
        'repair_maximum_absolute_change',
        'manual_genome_sha256',
        'repaired_genome_sha256',
        'bounds_sha256',
        'bounds',
    }
    if set(contract) != expected or contract['schema_version'] != 1:
        raise ValueError('genome contract schema or fields are incomplete')
    if (
        contract['representation'] != 'centre_width_pairs_memberships_only'
        or contract['mamdani_gene_count'] != 30
        or contract['zero_order_sugeno_gene_count'] != 31
        or contract['first_order_sugeno_gene_count'] != 61
        or contract['partition_gene_counts'] != {'error': 10, 'outdoor': 6, 'output': 14}
        or contract['rule_table_outside_genome'] is not True
        or contract['roundtrip_exact'] is not True
        or contract['repair_idempotent'] is not True
    ):
        raise ValueError('genome contract violates the frozen representation')
    bounds = np.asarray(contract['bounds'], dtype=np.float64)
    if bounds.shape != (30, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError('genome contract bounds are invalid')
    if contract['bounds_sha256'] != sha256_bytes(np.ascontiguousarray(bounds).tobytes()):
        raise ValueError('genome contract bounds hash disagrees')
    for name in ('rule_table_sha256', 'manual_genome_sha256', 'repaired_genome_sha256'):
        if re.fullmatch(r'[0-9a-f]{64}', str(contract[name])) is None:
            raise ValueError(f'genome contract {name} is invalid')
    return contract


def _validate_ga_probe(payload: bytes) -> dict[str, Any]:
    probe = _canonical_json_payload(payload, 'GA probe')
    expected = {
        'schema_version',
        'algorithm',
        'objective',
        'sense',
        'dimensions',
        'seed_sequence',
        'settings',
        'initial_best_fitness',
        'best_fitness',
        'improvement',
        'evaluations',
        'best_genome',
        'history',
        'history_sha256',
    }
    if set(probe) != expected or probe['schema_version'] != 1:
        raise ValueError('GA probe schema or fields are incomplete')
    settings = probe['settings']
    if not isinstance(settings, dict) or set(settings) != {
        'population_size',
        'generations',
        'elite_count',
        'tournament_size',
        'crossover_probability',
        'crossover_eta',
        'mutation_probability',
        'mutation_eta',
    }:
        raise ValueError('GA probe settings are incomplete')
    history = np.asarray(probe['history'], dtype=np.float64)
    best_genome = np.asarray(probe['best_genome'], dtype=np.float64)
    initial = float(probe['initial_best_fitness'])
    best = float(probe['best_fitness'])
    expected_evaluations = settings['population_size'] + settings['generations'] * (
        settings['population_size'] - settings['elite_count']
    )
    if (
        probe['algorithm'] != 'real_coded_ga_sbx_polynomial_mutation_elitism'
        or probe['objective'] != 'sphere_sum_of_squares'
        or probe['sense'] != 'minimize'
        or probe['dimensions'] != 2
        or not isinstance(probe['seed_sequence'], list)
        or len(probe['seed_sequence']) != 2
        or history.shape != (settings['generations'] + 1,)
        or best_genome.shape != (2,)
        or not np.isfinite(history).all()
        or not np.isfinite(best_genome).all()
        or np.any(np.diff(history) > 1e-12)
        or not np.isclose(history[0], initial, rtol=0.0, atol=1e-14)
        or not np.isclose(history[-1], best, rtol=0.0, atol=1e-14)
        or not best < initial
        or not np.isclose(probe['improvement'], initial - best, rtol=0.0, atol=1e-14)
        or probe['evaluations'] != expected_evaluations
        or np.any(np.abs(best_genome) > 5.0)
    ):
        raise ValueError('GA probe does not demonstrate deterministic improvement')
    if probe['history_sha256'] != sha256_bytes(np.ascontiguousarray(history).tobytes()):
        raise ValueError('GA probe history hash disagrees')
    return probe


def _validate_cec_evidence(
    audit_payload: bytes,
    checks_payload: bytes,
    identity: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    audit = _canonical_json_payload(audit_payload, 'CEC source audit')
    if set(audit) != {
        'schema_version',
        'cec_support_sha256',
        'source_url',
        'retrieval_date',
        'archive',
        'files',
    } or audit['schema_version'] != 1:
        raise ValueError('CEC source audit fields are incomplete')
    archive = audit['archive']
    files = audit['files']
    if (
        not isinstance(audit['source_url'], str)
        or not audit['source_url'].startswith('https://')
        or not isinstance(audit['retrieval_date'], str)
        or not audit['retrieval_date']
        or not isinstance(archive, dict)
        or set(archive) != {'original_name', 'sha256'}
        or re.fullmatch(r'[0-9a-f]{64}', str(archive['sha256'])) is None
        or not isinstance(files, dict)
        or set(files) != {'f6', 'f9'}
    ):
        raise ValueError('CEC source audit provenance is incomplete')
    support_mapping: dict[str, str] = {}
    for name, expected_bias, expected_bounds in (
        ('f6', 390.0, [-100.0, 100.0]),
        ('f9', -330.0, [-5.0, 5.0]),
    ):
        metadata = files[name]
        if (
            not isinstance(metadata, dict)
            or set(metadata)
            != {'original_name', 'sha256', 'values', 'bias', 'bounds', 'formula'}
            or not isinstance(metadata['original_name'], str)
            or not metadata['original_name']
            or re.fullmatch(r'[0-9a-f]{64}', str(metadata['sha256'])) is None
            or metadata['values'] != 100
            or metadata['bias'] != expected_bias
            or metadata['bounds'] != expected_bounds
            or not isinstance(metadata['formula'], str)
            or not metadata['formula']
        ):
            raise ValueError(f'CEC source audit fields are incomplete for {name}')
        support_mapping[metadata['original_name']] = metadata['sha256']
    observed_support_hash = hashlib.sha256(
        json.dumps(support_mapping, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    if (
        audit['cec_support_sha256'] != observed_support_hash
        or identity['cec_support_sha256'] != observed_support_hash
    ):
        raise ValueError('CEC support audit and Stage 01 identity disagree')

    checks = _canonical_json_payload(checks_payload, 'CEC function checks')
    if set(checks) != {'schema_version', 'checks'} or checks['schema_version'] != 1:
        raise ValueError('CEC function check fields are incomplete')
    expected_checks = {'f6_d2', 'f6_d10', 'f9_d2', 'f9_d10'}
    if not isinstance(checks['checks'], dict) or set(checks['checks']) != expected_checks:
        raise ValueError('CEC function checks are incomplete')
    expected_fields = {
        'function',
        'dimension',
        'bounds',
        'bias',
        'support_filename',
        'support_sha256',
        'max_evaluations',
        'optimum_value',
        'optimum_error',
        'offset_value',
        'offset_delta',
        'expected_offset_delta',
        'formula_discriminator_passed',
    }
    for key, item in checks['checks'].items():
        name, dimension_text = key.split('_d', maxsplit=1)
        dimension = int(dimension_text)
        audit_item = files[name]
        expected_delta = 901.0 if name == 'f6' else 1.0
        if (
            not isinstance(item, dict)
            or set(item) != expected_fields
            or item['function'] != name
            or item['dimension'] != dimension
            or item['bounds'] != audit_item['bounds']
            or item['bias'] != audit_item['bias']
            or item['support_filename'] != audit_item['original_name']
            or item['support_sha256'] != audit_item['sha256']
            or item['max_evaluations'] != 10_000 * dimension
            or not np.isfinite(
                [
                    item['optimum_value'],
                    item['optimum_error'],
                    item['offset_value'],
                    item['offset_delta'],
                    item['expected_offset_delta'],
                ]
            ).all()
            or item['optimum_error'] > 1e-10
            or not np.isclose(item['optimum_value'], item['bias'], rtol=0.0, atol=1e-10)
            or not np.isclose(
                item['offset_value'] - item['optimum_value'],
                item['offset_delta'],
                rtol=0.0,
                atol=1e-10,
            )
            or item['expected_offset_delta'] != expected_delta
            or not np.isclose(item['offset_delta'], expected_delta, rtol=0.0, atol=1e-10)
            or item['formula_discriminator_passed'] is not True
        ):
            raise ValueError(f'CEC function check {key} is incomplete or incorrect')
    return audit, checks


def validate_stage01_payloads(
    payloads: Mapping[str, bytes],
    identity: Mapping[str, str],
) -> dict[str, Any]:
    '''Fail closed unless every Stage 01 payload is present, substantive, and bound.'''

    verified_identity = _validated_identity(identity)
    supplied = dict(payloads)
    if set(supplied) != set(STAGE01_PAYLOAD_PATHS):
        missing = sorted(set(STAGE01_PAYLOAD_PATHS) - set(supplied))
        unexpected = sorted(set(supplied) - set(STAGE01_PAYLOAD_PATHS))
        raise ValueError(
            f'required Stage 01 payload set disagrees; missing={missing}, unexpected={unexpected}'
        )
    for name, payload in supplied.items():
        if not isinstance(payload, bytes) or not payload:
            raise ValueError(f'required Stage 01 payload must be non-empty bytes: {name}')

    pytest_summary = _canonical_json_payload(
        supplied['pytest_summary.json'],
        'pytest summary',
    )
    _validate_pytest_evidence(supplied['pytest.log'], pytest_summary)

    png_diagnostics = {
        name: _validate_nonblank_png(payload, name)
        for name, payload in supplied.items()
        if name.endswith('.png')
    }
    activation_evidence = _validate_rule_evidence(supplied)
    surface_diagnostics = _validate_surface_evidence(
        supplied['part1/manual_control_surface.npz']
    )
    trace_diagnostics = _validate_trace(supplied['part1/cold_start_trace.csv'])
    source_manifest = _validate_source_manifest(
        supplied['source_manifest.json'],
        verified_identity,
    )
    reference_manifest = _validate_reference_manifest(
        supplied['part2/reference_split_manifest.json'],
        verified_identity,
    )
    genome_contract = _validate_genome_contract(supplied['part2/genome_contract.json'])
    ga_probe = _validate_ga_probe(supplied['part2/ga_probe.json'])
    cec_audit, cec_checks = _validate_cec_evidence(
        supplied['part3/cec_source_audit.json'],
        supplied['part3/cec_function_checks.json'],
        verified_identity,
    )

    manifest = _canonical_json_payload(supplied['manifest.json'], 'Stage 01 root manifest')
    expected_manifest_fields = {
        'schema_version',
        'stage',
        'run_id',
        'identity',
        'identity_sha256',
        'required_payloads',
        'behavioral_anchors',
        'surface_resolutions',
        'surface_diagnostics',
        'demo_producer',
        'files',
    }
    expected_run_id = f'stage01-{canonical_json_sha256(verified_identity)[:16]}'
    if (
        set(manifest) != expected_manifest_fields
        or manifest['schema_version'] != 1
        or manifest['stage'] != 'task2-stage01-foundations'
        or manifest['run_id'] != expected_run_id
        or manifest['identity'] != verified_identity
        or manifest['identity_sha256'] != canonical_json_sha256(verified_identity)
        or manifest['required_payloads'] != list(STAGE01_PAYLOAD_PATHS)
        or manifest['behavioral_anchors'] != [name for name, _, _ in STAGE01_ANCHORS]
        or manifest['surface_resolutions'] != [41, 101]
        or manifest['surface_diagnostics'] != surface_diagnostics
        or manifest['demo_producer'] != 'task2.demo.DemoPresenter.save_snapshot'
    ):
        raise ValueError('Stage 01 root manifest identity or fields disagree')
    expected_file_names = set(STAGE01_PAYLOAD_PATHS) - {'manifest.json'}
    if not isinstance(manifest['files'], dict) or set(manifest['files']) != expected_file_names:
        raise ValueError('Stage 01 root manifest file inventory is incomplete')
    for name in sorted(expected_file_names):
        metadata = manifest['files'][name]
        if (
            not isinstance(metadata, dict)
            or set(metadata) != {'sha256', 'size'}
            or metadata['sha256'] != sha256_bytes(supplied[name])
            or metadata['size'] != len(supplied[name])
        ):
            raise ValueError(f'Stage 01 root manifest hash disagrees for {name}')

    return {
        'valid': True,
        'run_id': expected_run_id,
        'identity': verified_identity,
        'payload_paths': sorted(supplied),
        'payload_set_sha256': canonical_json_sha256(manifest['files']),
        'png_diagnostics': png_diagnostics,
        'surface_diagnostics': surface_diagnostics,
        'trace_diagnostics': trace_diagnostics,
        'pytest': pytest_summary,
        'source_file_count': len(source_manifest['files']),
        'reference_split_sha256': reference_manifest['split_sha256'],
        'rule_anchor_count': len(activation_evidence['cases']),
        'genome_rule_table_sha256': genome_contract['rule_table_sha256'],
        'ga_history_sha256': ga_probe['history_sha256'],
        'cec_archive_sha256': cec_audit['archive']['sha256'],
        'cec_check_count': len(cec_checks['checks']),
    }


def _validate_current_stage01_identity(
    repo_root: str | Path,
    expected_identity: Mapping[str, str],
) -> None:
    root = Path(repo_root).resolve()
    source_manifest = _source_manifest(root)
    if source_manifest['source_sha256'] != expected_identity['source_sha256']:
        raise ValueError('current source hash disagrees with the Stage 01 identity')
    config = load_task2_config(root / 'configs' / 'task2.yaml')
    reference_frame = generate_reference_data(
        config.reference_data.count,
        config.seeds.lhs_stream[0],
    )
    cec_source_audit(data_dir=root / 'data' / 'raw' / 'cec2005')
    current = {
        'config_sha256': canonical_config_hash(config),
        'source_sha256': str(source_manifest['source_sha256']),
        'input_sha256': reference_frame_sha256(reference_frame),
        'cec_support_sha256': CEC_SUPPORT_SHA256,
    }
    if current != dict(expected_identity):
        raise ValueError('current config, source, input, or CEC identity disagrees with Stage 01')


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f'Stage 01 checkpoint is missing: {path}')
    return _canonical_json_payload(path.read_bytes(), 'Stage 01 checkpoint')


def build_stage01(
    *,
    repo_root: str | Path = REPO_ROOT,
    artifact_root: str | Path = DEFAULT_ARTIFACT_ROOT,
    pytest_log: bytes | None = None,
    pytest_summary: Mapping[str, Any] | None = None,
) -> Stage01BuildResult:
    '''Publish one immutable Stage 01 run and its atomic checkpoint.'''

    root = Path(repo_root).resolve()
    artifacts = Path(artifact_root).resolve()
    checkpoint_path = artifacts / STAGE01_CHECKPOINT
    if checkpoint_path.exists():
        verified = verify_stage01(artifact_root=artifacts)
        return Stage01BuildResult(
            run_id=str(verified['run_id']),
            identity=dict(verified['identity']),
            final_path=Path(str(verified['final_path'])),
            checkpoint_path=checkpoint_path,
            created=False,
        )
    if (pytest_log is None) != (pytest_summary is None):
        raise ValueError('pytest log and summary must be supplied together')
    if pytest_log is None:
        pytest_log, generated_summary = run_task2_tests(root)
        pytest_summary = generated_summary
    assert pytest_summary is not None
    bundle = create_stage01_bundle(
        repo_root=root,
        pytest_log=pytest_log,
        pytest_summary=pytest_summary,
    )
    run = ArtifactRun.open(artifacts / 'stage01', bundle.run_id, bundle.identity)
    if run.final_path.exists():
        finalized = run.finalize(required_paths=STAGE01_PAYLOAD_PATHS)
    else:
        for relative, payload in bundle.payloads.items():
            run.write_bytes(relative, payload)
        finalized = run.finalize(required_paths=STAGE01_PAYLOAD_PATHS)

    _validate_current_stage01_identity(root, bundle.identity)
    state_path = finalized.path / '.artifact-state.json'
    state = _load_json_bytes(state_path.read_bytes(), 'artifact state')
    if not isinstance(state.get('files'), dict) or set(state['files']) != set(STAGE01_PAYLOAD_PATHS):
        raise ValueError('finalized Stage 01 artifact contains an unexpected payload inventory')
    validation = validate_stage01_payloads(bundle.payloads, bundle.identity)
    checkpoint = {
        'schema_version': 1,
        'stage': 'task2-stage01-foundations',
        'run_id': bundle.run_id,
        'identity': dict(bundle.identity),
        'identity_sha256': canonical_json_sha256(dict(bundle.identity)),
        'artifact_relative_path': (Path('stage01') / bundle.run_id).as_posix(),
        'artifact_state_sha256': sha256_file(state_path),
        'manifest_sha256': sha256_bytes(bundle.payloads['manifest.json']),
        'source_manifest_sha256': sha256_bytes(bundle.payloads['source_manifest.json']),
        'pytest_summary_sha256': sha256_bytes(bundle.payloads['pytest_summary.json']),
        'payload_set_sha256': validation['payload_set_sha256'],
    }
    checkpoint_created = publish_json_once(checkpoint_path, checkpoint)
    verify_stage01(artifact_root=artifacts)
    return Stage01BuildResult(
        run_id=bundle.run_id,
        identity=bundle.identity,
        final_path=finalized.path,
        checkpoint_path=checkpoint_path,
        created=bool(finalized.created or checkpoint_created),
    )


def verify_stage01(
    *,
    artifact_root: str | Path = DEFAULT_ARTIFACT_ROOT,
    repo_root: str | Path = REPO_ROOT,
    check_current_source: bool = False,
) -> dict[str, Any]:
    '''Verify the stored Stage 01 snapshot internally, optionally checking today's tree.'''

    if not isinstance(check_current_source, bool):
        raise TypeError('check_current_source must be a boolean')
    artifacts = Path(artifact_root).resolve()
    checkpoint_path = artifacts / STAGE01_CHECKPOINT
    checkpoint = _load_checkpoint(checkpoint_path)
    expected_checkpoint_fields = {
        'schema_version',
        'stage',
        'run_id',
        'identity',
        'identity_sha256',
        'artifact_relative_path',
        'artifact_state_sha256',
        'manifest_sha256',
        'source_manifest_sha256',
        'pytest_summary_sha256',
        'payload_set_sha256',
    }
    if set(checkpoint) != expected_checkpoint_fields or checkpoint['schema_version'] != 1:
        raise ValueError('Stage 01 checkpoint schema or fields are incomplete')
    identity = _validated_identity(checkpoint['identity'])
    expected_run_id = f'stage01-{canonical_json_sha256(identity)[:16]}'
    expected_relative = (Path('stage01') / expected_run_id).as_posix()
    if (
        checkpoint['stage'] != 'task2-stage01-foundations'
        or checkpoint['run_id'] != expected_run_id
        or checkpoint['identity_sha256'] != canonical_json_sha256(identity)
        or checkpoint['artifact_relative_path'] != expected_relative
    ):
        raise ValueError('Stage 01 checkpoint identity or run path disagrees')
    final_path = artifacts / 'stage01' / expected_run_id
    if not final_path.is_dir():
        raise ValueError('required finalized Stage 01 artifact directory is missing')
    run = ArtifactRun(artifacts / 'stage01', expected_run_id, identity)
    finalized = run.finalize(required_paths=STAGE01_PAYLOAD_PATHS)
    state_path = finalized.path / '.artifact-state.json'
    if checkpoint['artifact_state_sha256'] != sha256_file(state_path):
        raise ValueError('Stage 01 checkpoint artifact-state hash disagrees')
    state = _load_json_bytes(state_path.read_bytes(), 'artifact state')
    if not isinstance(state.get('files'), dict) or set(state['files']) != set(STAGE01_PAYLOAD_PATHS):
        raise ValueError('finalized Stage 01 artifact payload inventory is not exact')
    payloads = {
        relative: (finalized.path / Path(relative)).read_bytes()
        for relative in STAGE01_PAYLOAD_PATHS
    }
    validation = validate_stage01_payloads(payloads, identity)
    if (
        checkpoint['manifest_sha256'] != sha256_bytes(payloads['manifest.json'])
        or checkpoint['source_manifest_sha256']
        != sha256_bytes(payloads['source_manifest.json'])
        or checkpoint['pytest_summary_sha256']
        != sha256_bytes(payloads['pytest_summary.json'])
        or checkpoint['payload_set_sha256'] != validation['payload_set_sha256']
    ):
        raise ValueError('Stage 01 checkpoint payload hashes disagree')
    if check_current_source:
        _validate_current_stage01_identity(repo_root, identity)
    return {
        **validation,
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_sha256': sha256_file(checkpoint_path),
        'final_path': str(finalized.path),
        'artifact_state_sha256': checkpoint['artifact_state_sha256'],
        'historical_snapshot_only': not check_current_source,
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _emit(payload: object) -> None:
    print(json.dumps(payload, sort_keys=True, indent=2, default=_json_ready))


def _controller(config_path: str | Path) -> tuple[object, MamdaniFLC]:
    config = load_task2_config(config_path)
    return config, MamdaniFLC(manual_parameters(config))


def _build_stage01_command(arguments: argparse.Namespace) -> int:
    result = build_stage01(
        repo_root=REPO_ROOT,
        artifact_root=arguments.artifact_root,
    )
    verified = verify_stage01(artifact_root=arguments.artifact_root)
    _emit(
        {
            'created': result.created,
            'run_id': result.run_id,
            'identity': dict(result.identity),
            'final_path': str(result.final_path),
            'checkpoint_path': str(result.checkpoint_path),
            'checkpoint_sha256': verified['checkpoint_sha256'],
            'artifact_state_sha256': verified['artifact_state_sha256'],
            'payload_set_sha256': verified['payload_set_sha256'],
        }
    )
    return 0


def _verify_stage01_command(arguments: argparse.Namespace) -> int:
    verified = verify_stage01(
        artifact_root=arguments.artifact_root,
        repo_root=REPO_ROOT,
        check_current_source=arguments.check_current_source,
    )
    _emit(verified)
    return 0


def _optimise_flc_command(arguments: argparse.Namespace) -> int:
    config = load_task2_config(arguments.config)
    if arguments.probe:
        _emit(
            run_flc_probe(
                config=config,
                seed=config.seeds.flc_ga[0],
                generations=5 if arguments.generations is None else arguments.generations,
            )
        )
        return 0
    if arguments.generations is not None:
        raise ValueError('--generations is probe-only; the full run is frozen at 120')
    result = run_flc_optimisation(
        config=config,
        repo_root=REPO_ROOT,
        artifact_root=arguments.artifact_root,
    )
    verified = verify_flc_selection(
        artifact_root=arguments.artifact_root,
        config=config,
        repo_root=REPO_ROOT,
    )
    _emit(
        {
            'mode': 'full-validation-selection',
            'created': result.created,
            'selection_manifest_path': str(result.selection_manifest_path),
            'selection_manifest_sha256': result.selection_manifest_sha256,
            'seed_paths': [str(path) for path in result.seed_paths],
            'training_evaluations_total': verified['training_evaluations_total'],
            'validation_checkpoints_total': verified['validation_checkpoints_total'],
            'held_test_status': verified['held_test_status'],
        }
    )
    return 0


def _finalise_flc_command(arguments: argparse.Namespace) -> int:
    from task2.flc_finalisation import finalise_flc

    config = load_task2_config(arguments.config)
    record = finalise_flc(
        config,
        selection_manifest_path=arguments.selection_manifest,
        repo_root=REPO_ROOT,
        output_path=arguments.output,
    )
    _emit(
        {
            'stage': record['stage'],
            'held_test_status': record['held_test_status'],
            'output_path': str(arguments.output),
            'identity_sha256': record['identity_sha256'],
            'optimised_rmse': record['results']['optimised']['rmse'],
            'manual_rmse': record['results']['manual']['rmse'],
            'rmse_relative_improvement': record['improvement']['rmse_relative'],
            'safety_feasible': record['safety']['feasible'],
        }
    )
    return 0


def _run_cec_command(arguments: argparse.Namespace) -> int:
    config = load_task2_config(arguments.config)
    source_manifest = cec_experiment_source_manifest(REPO_ROOT)
    source_hash = str(source_manifest['source_sha256'])
    artifact_root = Path(arguments.artifact_root)
    source_manifest_path = (
        artifact_root / 'source-manifests' / f'{source_hash}.json'
    )
    manifest_created = publish_json_once(source_manifest_path, source_manifest)
    records = run_cec_matrix(
        config,
        artifact_root=artifact_root,
        source_sha256=source_hash,
        data_dir=REPO_ROOT / 'data' / 'raw' / 'cec2005',
    )
    _emit(
        {
            'run_count': len(records),
            'total_evaluations': sum(record.evaluations for record in records),
            'config_sha256': canonical_config_hash(config),
            'source_sha256': source_hash,
            'cec_support_sha256': CEC_SUPPORT_SHA256,
            'source_manifest_path': str(source_manifest_path),
            'source_manifest_created': manifest_created,
            'artifact_root': str(artifact_root),
        }
    )
    return 0


def _probe_cec_command(arguments: argparse.Namespace) -> int:
    config = load_task2_config(arguments.config)
    output_dir = Path(arguments.output_dir).resolve()
    cec_artifact_root = Path(arguments.cec_artifact_root).resolve()
    if output_dir == cec_artifact_root or cec_artifact_root in output_dir.parents:
        raise ValueError('probe output directory must be outside the CEC artifact root')
    payload = generate_cec_probe(
        config,
        repo_root=REPO_ROOT,
        cec_artifact_root=cec_artifact_root,
    )
    payload_sha256 = canonical_json_sha256(payload)
    probe_path = output_dir / (
        f'cec-10-percent-probe-v2-{payload_sha256[:16]}.json'
    )
    created = publish_json_once(probe_path, payload)
    runs = payload.get('runs', [])
    _emit(
        {
            'probe_path': str(probe_path),
            'payload_sha256': payload_sha256,
            'source_sha256': payload.get('source_sha256'),
            'config_sha256': payload.get('config_sha256'),
            'run_count': len(runs),
            'total_optimisation_objective_evaluations': sum(
                int(row.get('objective_evaluations_observed', 0))
                for row in runs
            ),
            'total_review_only_objective_evaluations': sum(
                int(row.get('review_only_objective_evaluations', 0))
                for row in runs
            ),
            'created': created,
        }
    )
    return 0


def _config_hash(arguments: argparse.Namespace) -> int:
    config = load_task2_config(arguments.config)
    _emit({"config_sha256": canonical_config_hash(config)})
    return 0


def _surface_audit(arguments: argparse.Namespace) -> int:
    config, controller = _controller(arguments.config)
    points = arguments.points or config.diagnostics.curvature_grid_points
    error_grid = np.linspace(*controller.parameters.error_universe, points, dtype=np.float64)
    outdoor_grid = np.linspace(*controller.parameters.outdoor_universe, points, dtype=np.float64)
    surface = control_surface(controller, error_grid, outdoor_grid)
    diagnostics = monotonicity_diagnostics(
        surface,
        error_grid,
        outdoor_grid,
        minimum_error_slope=config.diagnostics.minimum_error_slope,
        maximum_outdoor_slope=config.diagnostics.maximum_outdoor_slope,
    )
    _emit(
        {
            "config_sha256": canonical_config_hash(config),
            "grid_points": points,
            "units": "HVAC percentage points per degree Celsius",
            "diagnostics": diagnostics,
        }
    )
    return 0


def _simulate(arguments: argparse.Namespace) -> int:
    config, controller = _controller(arguments.config)
    catalogue = scenario_catalogue(config.simulation)
    names = tuple(catalogue) if arguments.scenario == "all" else (arguments.scenario,)
    summaries: list[dict[str, object]] = []
    for name in names:
        trace = simulate_room(controller, catalogue[name], config.simulation)
        statuses = Counter(status.value for status in trace.status)
        summaries.append(
            {
                "scenario": name,
                "steps": int(trace.command.size),
                "final_room_temperature": float(trace.room_temperature[-1]),
                "final_preferred_temperature": float(trace.preferred_temperature[-1]),
                "final_absolute_comfort_error": float(
                    abs(trace.preferred_temperature[-1] - trace.room_temperature[-1])
                ),
                "minimum_command": float(np.min(trace.command)),
                "maximum_command": float(np.max(trace.command)),
                "status_counts": dict(sorted(statuses.items())),
            }
        )
    _emit(
        {
            "config_sha256": canonical_config_hash(config),
            "scenarios": summaries,
        }
    )
    return 0


def _demo(arguments: argparse.Namespace) -> int:
    _, controller = _controller(arguments.config)
    presenter = DemoPresenter(controller)
    if arguments.snapshot is not None:
        destination = presenter.save_snapshot(
            arguments.snapshot,
            error=arguments.error,
            outdoor=arguments.outdoor,
            manual_override=arguments.manual_override,
        )
        _emit({"snapshot": str(destination), "bytes": destination.stat().st_size})
        return 0
    presenter.set_inputs(
        error=arguments.error,
        outdoor=arguments.outdoor,
        manual_override=arguments.manual_override,
    )
    presenter.create_figure(interactive=True)
    import matplotlib.pyplot as plt

    plt.show()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aml-task2",
        description="Task 2 Mamdani fuzzy controller and reproducibility commands",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    config_hash = commands.add_parser("config-hash", help="print the canonical strict-config hash")
    config_hash.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    config_hash.set_defaults(handler=_config_hash)

    surface = commands.add_parser(
        "surface-audit",
        help="evaluate the manual FLC and resolution-normalized safety slopes",
    )
    surface.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    surface.add_argument("--points", type=int, choices=(41, 101), default=None)
    surface.set_defaults(handler=_surface_audit)

    simulation = commands.add_parser("simulate", help="run deterministic closed-loop scenarios")
    simulation.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    simulation.add_argument(
        "--scenario",
        choices=(
            "all",
            "cold-start",
            "comfortable",
            "hot-outdoor",
            "setpoint-change",
            "sensor-fault",
            "manual-override",
        ),
        default="all",
    )
    simulation.set_defaults(handler=_simulate)

    demo = commands.add_parser("demo", help="open the real UI or save its deterministic snapshot")
    demo.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    demo.add_argument("--snapshot", type=Path)
    demo.add_argument("--error", type=float, default=-7.0)
    demo.add_argument("--outdoor", type=float, default=35.0)
    demo.add_argument("--manual-override", type=float, default=None)
    demo.set_defaults(handler=_demo)

    stage01_build = commands.add_parser(
        'build-stage01',
        help='run the Task 2 tests and atomically publish Stage 01 evidence',
    )
    stage01_build.add_argument(
        '--artifact-root',
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
    )
    stage01_build.set_defaults(handler=_build_stage01_command)

    stage01_verify = commands.add_parser(
        'verify-stage01',
        help='verify the immutable Stage 01 evidence checkpoint',
    )
    stage01_verify.add_argument(
        '--artifact-root',
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
    )
    stage01_verify.add_argument('--check-current-source', action='store_true')
    stage01_verify.set_defaults(handler=_verify_stage01_command)

    optimise_flc = commands.add_parser(
        'optimise-flc',
        help='probe or run the frozen five-seed train/validation FLC optimisation',
    )
    optimise_flc.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    optimise_flc.add_argument(
        '--artifact-root',
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
    )
    optimise_flc.add_argument('--probe', action='store_true')
    optimise_flc.add_argument('--generations', type=int, default=None)
    optimise_flc.set_defaults(handler=_optimise_flc_command)

    finalise_flc_parser = commands.add_parser(
        'finalise-flc',
        help='open the sealed held partition once and score the selected controller',
    )
    finalise_flc_parser.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    finalise_flc_parser.add_argument('--selection-manifest', type=Path, required=True)
    finalise_flc_parser.add_argument('--output', type=Path, required=True)
    finalise_flc_parser.set_defaults(handler=_finalise_flc_command)

    run_cec = commands.add_parser(
        'run-cec',
        help='run or resume the frozen source-bound 120-run CEC matrix',
    )
    run_cec.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    run_cec.add_argument(
        '--artifact-root',
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT / 'cec-runs',
    )
    run_cec.set_defaults(handler=_run_cec_command)

    probe_cec = commands.add_parser(
        'probe-cec',
        help='run and atomically publish the provenance-rich eight-row CEC probe',
    )
    probe_cec.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    probe_cec.add_argument(
        '--output-dir',
        type=Path,
        default=(
            REPO_ROOT
            / '.superpowers'
            / 'sdd'
            / '2026-08-28-task2-fuzzy-evolutionary-implementation'
        ),
    )
    probe_cec.add_argument(
        '--cec-artifact-root',
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT / 'cec-runs',
    )
    probe_cec.set_defaults(handler=_probe_cec_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    return int(arguments.handler(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
