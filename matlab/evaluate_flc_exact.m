function [command, strengths, aggregated, grid] = evaluate_flc_exact(p, inputs)
%EVALUATE_FLC_EXACT Toolbox-independent implementation of the retained fuzzy core.
% inputs is N-by-2 [preferred-minus-room temperature, outdoor temperature].
% Input values must already lie in the FLC domain. Outer guard is separate.
validateattributes(inputs, {'numeric'}, {'2d','ncols',2,'real','finite','nonempty'});
assert(all(inputs(:,1) >= p.error_universe(1) & inputs(:,1) <= p.error_universe(2)), 'Error outside FLC domain.');
assert(all(inputs(:,2) >= p.outdoor_universe(1) & inputs(:,2) <= p.outdoor_universe(2)), 'Outdoor outside FLC domain.');
errorMF = partition(inputs(:,1), p.error_sets);
outdoorMF = partition(inputs(:,2), p.outdoor_sets);
grid = linspace(p.output_universe(1), p.output_universe(2), p.output_grid_points);
outputMF = partition(grid(:), p.output_sets);
aggregated = zeros(size(inputs,1), numel(grid));
strengths = zeros(size(inputs,1), 15);
k = 0;
for i = 1:5
    for j = 1:3
        k = k + 1;
        strengths(:,k) = min(errorMF(:,i), outdoorMF(:,j));
        consequent = p.rule_table(i,j) + 1;
        implied = min(strengths(:,k), outputMF(:,consequent)');
        aggregated = max(aggregated, implied);
    end
end
area = trapz(grid, aggregated, 2);
command = zeros(size(area));
active = area > eps;
moment = trapz(grid, aggregated .* grid, 2);
command(active) = moment(active) ./ area(active);
command = min(p.output_universe(2), max(p.output_universe(1), command));
end

function values = partition(x, sets)
values = zeros(numel(x), numel(sets));
for i = 1:numel(sets)
    s = sets(i);
    if s.left_shoulder
        y = 1 - max(0, x - s.centre) / s.width;
    elseif s.right_shoulder
        y = 1 - max(0, s.centre - x) / s.width;
    else
        y = 1 - abs(x - s.centre) / s.width;
    end
    values(:,i) = max(0, min(1, y));
end
end
