function [fis, parameters] = build_assistive_flc(whichController)
%BUILD_ASSISTIVE_FLC Construct the frozen manual or GA-selected Mamdani FIS.
% Requires MATLAB with Fuzzy Logic Toolbox. The tuned genome is loaded from
% retained selection evidence; this function never trains or tunes a model.
if nargin < 1
    whichController = 'manual';
end
whichController = validatestring(whichController, {'manual','optimised'});
folder = fileparts(mfilename('fullpath'));
addpath(folder); % Custom centroid must be on the MATLAB path.
allParameters = jsondecode(fileread(fullfile(folder, 'flc_parameters.json')));
parameters = allParameters.(whichController);
fis = mamfis('Name', whichController, 'AndMethod', 'min', 'OrMethod', 'max', ...
    'ImplicationMethod', 'min', 'AggregationMethod', 'max', ...
    'DefuzzificationMethod', 'centroid_trapz');
fis = addInput(fis, parameters.error_universe(:)', 'Name', 'error');
fis = addInput(fis, parameters.outdoor_universe(:)', 'Name', 'outdoor');
fis = addOutput(fis, parameters.output_universe(:)', 'Name', 'command');
fis = add_partition(fis, 'error', parameters.error_sets, parameters.error_universe);
fis = add_partition(fis, 'outdoor', parameters.outdoor_sets, parameters.outdoor_universe);
fis = add_partition(fis, 'command', parameters.output_sets, parameters.output_universe);
rules = zeros(15, 5);
k = 0;
for i = 1:5
    for j = 1:3
        k = k + 1;
        % MATLAB indexes MFs from 1, whereas retained Python rules start at 0.
        rules(k, :) = [i j parameters.rule_table(i,j) + 1 1 1];
    end
end
fis = addRule(fis, rules);
end

function fis = add_partition(fis, name, sets, bounds)
for i = 1:numel(sets)
    item = sets(i);
    c = item.centre;
    w = item.width;
    if item.left_shoulder
        kind = 'trapmf'; values = [bounds(1) bounds(1) c c+w];
    elseif item.right_shoulder
        kind = 'trapmf'; values = [c-w c bounds(2) bounds(2)];
    else
        kind = 'trimf'; values = [c-w c c+w];
    end
    fis = addMF(fis, name, kind, values, 'Name', item.name);
end
end
