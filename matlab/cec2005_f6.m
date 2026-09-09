function value = cec2005_f6(x)
%CEC2005_F6 Official shifted Rosenbrock F6, bias 390, D=2 or D=10.
% Each row of x is one candidate. Use value-390 for nonnegative error.
% Search domain [-100,100]^D. The official suite classifies F6 as multimodal.
validateattributes(x, {'numeric'}, {'2d','real','finite','nonempty'});
d = size(x,2);
assert(ismember(d, [2 10]), 'The coursework supports D=2 and D=10.');
o = load_cec_shift('f6', d);
z = x - o + 1;
value = sum(100 * (z(:,1:end-1).^2 - z(:,2:end)).^2 + (z(:,1:end-1)-1).^2, 2) + 390;
end
