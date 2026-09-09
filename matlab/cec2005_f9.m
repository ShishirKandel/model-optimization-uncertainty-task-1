function value = cec2005_f9(x)
%CEC2005_F9 Official shifted Rastrigin F9, bias -330, D=2 or D=10.
% Each row of x is one candidate. Use value+330 for nonnegative error.
% Search domain [-5,5]^D; non-rotated, separable, multimodal benchmark.
validateattributes(x, {'numeric'}, {'2d','real','finite','nonempty'});
d = size(x,2);
assert(ismember(d, [2 10]), 'The coursework supports D=2 and D=10.');
o = load_cec_shift('f9', d);
z = x - o;
value = sum(z.^2 - 10*cos(2*pi*z) + 10, 2) - 330;
end
