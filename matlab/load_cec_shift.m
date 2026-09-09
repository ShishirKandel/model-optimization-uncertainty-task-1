function shift = load_cec_shift(whichFunction, dimension)
%LOAD_CEC_SHIFT Read official data only after verifying its exact SHA-256.
switch whichFunction
    case 'f6'
        filename = 'rosenbrock_func_data.txt';
        expected = '8f6ddba631a4f5510a784ee150ae1e647cb49efc1ab7440ec4f55051418bad74';
    case 'f9'
        filename = 'rastrigin_func_data.txt';
        expected = '62c126326aab86ef096de4d0803c04e1da862a3deab6e01f0fbccceab0ebbc14';
    otherwise
        error('Unknown CEC function.');
end
path = fullfile(fileparts(mfilename('fullpath')), 'data', filename);
assert(strcmp(sha256_file(path), expected), 'Official CEC shift checksum mismatch.');
% Official fixed-width files contain repeated spaces; readmatrix may create NaNs.
% sscanf treats arbitrary whitespace as a numeric separator.
values = sscanf(fileread(path), '%f');
assert(numel(values) == 100 && all(isfinite(values)), 'Expected 100 finite shift values.');
shift = values(1:dimension)';
end
