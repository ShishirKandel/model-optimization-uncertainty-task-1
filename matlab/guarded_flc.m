function [command, status, clipped] = guarded_flc(p, error, outdoor, override)
%GUARDED_FLC Revised domain fallback, separate from the frozen fuzzy controller.
% Finite out-of-domain inputs are clipped, not classified as sensor faults.
% This is not a physical plausibility test or an occupant-safety guarantee.
clipped = false;
if nargin >= 4
    if ~valid_scalar(override)
        command = 0; status = 'invalid_manual_override'; return;
    end
    command = min(p.output_universe(2), max(p.output_universe(1), override));
    clipped = command ~= override;
    status = 'manual_override'; return;
end
if ~valid_scalar(error) || ~valid_scalar(outdoor)
    command = 0; status = 'sensor_fault'; return;
end
boundedError = min(p.error_universe(2), max(p.error_universe(1), error));
boundedOutdoor = min(p.outdoor_universe(2), max(p.outdoor_universe(1), outdoor));
clipped = boundedError ~= error || boundedOutdoor ~= outdoor;
[command, ~, aggregate] = evaluate_flc_exact(p, [boundedError boundedOutdoor]);
if ~any(aggregate > 0)
    status = 'no_rule_activation';
elseif clipped
    status = 'input_clipped';
else
    status = 'automatic';
end
end

function result = valid_scalar(value)
result = isnumeric(value) && ~islogical(value) && isreal(value) && ...
    isscalar(value) && isfinite(value);
end
