function command = centroid_trapz(x, membership)
%CENTROID_TRAPZ Match NumPy trapezoid integration, including half endpoint weights.
% Use evalfisOptions('NumSamplePoints',201) for the reported controller.
% MATLAB's built-in centroid uses a sample-weighted sum instead of trapz.
x = x(:);
membership = membership(:);
assert(numel(x) == numel(membership), 'Grid and membership lengths differ.');
area = trapz(x, membership);
if area <= eps
    command = 0;
else
    command = trapz(x, x .* membership) / area;
end
end
