function report = run_task2_matlab()
%RUN_TASK2_MATLAB Execute frozen FLC/CEC parity and export genuine MATLAB plots.
% Base MATLAB is sufficient. Fuzzy Logic Toolbox additionally checks native FIS.
% No optimisation, controller tuning or held-label evaluation is rerun.
base = fileparts(mfilename('fullpath'));
addpath(base);
stamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss_SSS'));
output = fullfile(base, 'results', stamp);
assert(~isfolder(output), 'Output timestamp already exists; run again.');
mkdir(output);
diary(fullfile(output, 'matlab_session.txt'));
cleanup = onCleanup(@() diary('off')); %#ok<NASGU>
parameters = jsondecode(fileread(fullfile(base, 'flc_parameters.json')));
hasFunctions = exist('mamfis','file') == 2;
hasLicense = logical(license('test','Fuzzy_Toolbox'));
hasFuzzy = hasFunctions && hasLicense;
toolbox = ver('fuzzy');
toolboxVersion = 'unavailable';
if ~isempty(toolbox)
    toolboxVersion = toolbox.Version;
end
implementation = 'standalone_mamdani';
if hasFuzzy
    implementation = 'standalone_and_fuzzy_toolbox_mamdani';
    options = evalfisOptions('NumSamplePoints', 201);
end
report = struct('matlab_executed',true, 'matlab_version',version, ...
    'timestamp',stamp, 'implementation',implementation, ...
    'fuzzy_toolbox_functions_available',hasFunctions, ...
    'fuzzy_toolbox_license_available',hasLicense, ...
    'fuzzy_toolbox_version',toolboxVersion, ...
    'fuzzy_logic_designer_executed',false, ...
    'output_grid_points',201, 'defuzzification','201-point trapezoidal centroid', ...
    'output_directory',output);
fprintf('MATLAB %s\nImplementation: %s\n', version, implementation);
fprintf('Fuzzy Toolbox functions: %d; licence: %d\n', hasFunctions, hasLicense);
fprintf('Output directory: %s\n', output);
names = {'manual','optimised'};
for index = 1:2
    name = names{index};
    p = parameters.(name);
    data = readmatrix(fullfile(base, 'data', [name '_parity.csv']));
    assert(size(data,1) == 1533 && size(data,2) == 18, 'Unexpected FLC parity data shape.');
    inputs = data(:,1:2);
    expected = data(:,3);
    [exact, strengths] = evaluate_flc_exact(p, inputs);
    errors = [max(abs(exact-expected)), max(abs(strengths-data(:,4:18)),[],'all')];
    assert(all(isfinite(errors)) && all(errors < 1e-9), 'Standalone parity failed for %s.', name);
    controllerReport = struct('rows',size(inputs,1), ...
        'standalone_python_max_abs_error',errors(1), ...
        'rule_strength_max_abs_error',errors(2), 'fuzzy_toolbox_checked',hasFuzzy);
    writetable(array2table([inputs expected exact exact-expected], ...
        'VariableNames',{'error','outdoor','python_command','matlab_command','difference'}), ...
        fullfile(output, [name '_parity.csv']));
    if hasFuzzy
        [fis, ~] = build_assistive_flc(name);
        actual = evalfis(fis, inputs, options);
        imported = readfis(fullfile(base, [name '.fis']));
        importedValues = evalfis(imported, inputs, options);
        toolboxErrors = [max(abs(actual-expected)), max(abs(importedValues-expected))];
        assert(all(isfinite(toolboxErrors)) && all(toolboxErrors < 1e-9), ...
            'Fuzzy Toolbox parity failed for %s.', name);
        controllerReport.toolbox_python_max_abs_error = toolboxErrors(1);
        controllerReport.imported_fis_python_max_abs_error = toolboxErrors(2);
        writeFIS(fis, fullfile(output, [name '_matlab.fis']));
    end
    controllerReport.guard_checks = check_guard(p, name, output);
    report.controllers.(name) = controllerReport;
    fprintf('%s: %d inputs; command error %.3g; rule-strength error %.3g\n', ...
        name, size(inputs,1), errors(1), errors(2));
end
report.figure_files = plot_standalone_flc(parameters, output);
for functionName = {'f6','f9'}
    name = functionName{1};
    evaluator = str2func(['cec2005_' name]);
    for dimension = [2 10]
        key = sprintf('%s_d%d', name, dimension);
        data = readmatrix(fullfile(base, 'data', ['cec_' key '_parity.csv']));
        actual = evaluator(data(:,1:dimension));
        expected = data(:,end);
        relative = max(abs(actual-expected) ./ max(1,abs(expected)));
        assert(isfinite(relative) && relative < 1e-12, 'CEC parity failed for %s.', key);
        report.cec.(key) = struct('rows',size(data,1), 'max_relative_error',relative);
        writematrix([data(:,1:dimension) expected actual actual-expected], ...
            fullfile(output, ['cec_' key '_parity.csv']));
        fprintf('%s: %d CEC inputs; relative error %.3g\n', key, size(data,1), relative);
    end
end
copyfile(fullfile(base,'flc_parameters.json'), fullfile(output,'flc_parameters.json'));
save(fullfile(output,'flc_geometry.mat'), 'parameters');
report.status = 'matlab_parity_and_figure_export_passed';
report.scope = ['Frozen Mamdani geometry, inference, CEC formulas and revised domain fallback. ' ...
    'Figures are MATLAB plots, not Designer screenshots. No GA rerun or held-label evaluation.'];
archiveName = ['matlab-results-' stamp '.zip'];
report.result_archive = archiveName;
fid = fopen(fullfile(output, 'matlab_validation.json'), 'w');
assert(fid ~= -1, 'Cannot write runtime report.');
fprintf(fid, '%s\n', jsonencode(report, 'PrettyPrint', true));
fclose(fid);
fprintf('All parity, guard and figure checks passed.\n');
diary('off');
entries = dir(output);
files = {entries(~[entries.isdir]).name};
assert(any(strcmp(files,'matlab_validation.json')), 'Runtime report missing.');
zip(fullfile(base, archiveName), files, output);
copyfile(fullfile(base,archiveName), fullfile(base,'matlab-results.zip'), 'f');
fprintf('PASS. Download %s (also copied to matlab-results.zip).\n', archiveName);
end

function count = check_guard(p, name, output)
% Validate explicit statuses, clipping, invalid sensors and override precedence.
cases = {'positive_error_boundary','negative_error_boundary','outdoor_boundary', ...
    'nan_sensor','logical_sensor','override_precedence','invalid_override','empty_override', ...
    'automatic_after_override'};
commands = zeros(numel(cases),1);
statuses = cell(numel(cases),1);
clippedFlags = false(numel(cases),1);
[commands(1),statuses{1},clippedFlags(1)] = guarded_flc(p,8.1,0);
assert(strcmp(statuses{1},'input_clipped') && clippedFlags(1));
assert(abs(commands(1)-evaluate_flc_exact(p,[8 0])) < 1e-12 && commands(1) > 0);
[commands(2),statuses{2},clippedFlags(2)] = guarded_flc(p,-8.1,0);
assert(strcmp(statuses{2},'input_clipped') && clippedFlags(2));
assert(abs(commands(2)-evaluate_flc_exact(p,[-8 0])) < 1e-12 && commands(2) < 0);
[commands(3),statuses{3},clippedFlags(3)] = guarded_flc(p,0,45);
assert(strcmp(statuses{3},'input_clipped') && clippedFlags(3));
assert(abs(commands(3)-evaluate_flc_exact(p,[0 40])) < 1e-12);
[commands(4),statuses{4},clippedFlags(4)] = guarded_flc(p,NaN,0);
[commands(5),statuses{5},clippedFlags(5)] = guarded_flc(p,true,0);
assert(all(commands(4:5) == 0) && all(strcmp(statuses(4:5),'sensor_fault')));
[commands(6),statuses{6},clippedFlags(6)] = guarded_flc(p,NaN,Inf,150);
assert(commands(6) == 100 && strcmp(statuses{6},'manual_override') && clippedFlags(6));
[commands(7),statuses{7},clippedFlags(7)] = guarded_flc(p,0,0,NaN);
[commands(8),statuses{8},clippedFlags(8)] = guarded_flc(p,0,0,[]);
assert(all(commands(7:8) == 0) && all(strcmp(statuses(7:8),'invalid_manual_override')));
[commands(9),statuses{9},clippedFlags(9)] = guarded_flc(p,2,15);
assert(strcmp(statuses{9},'automatic') && ~clippedFlags(9));
assert(abs(commands(9)-evaluate_flc_exact(p,[2 15])) < 1e-12);
writetable(table(cases',commands,statuses,clippedFlags, ...
    'VariableNames',{'scenario','command','status','clipped'}), ...
    fullfile(output,[name '_guard_checks.csv']));
count = numel(cases);
end
