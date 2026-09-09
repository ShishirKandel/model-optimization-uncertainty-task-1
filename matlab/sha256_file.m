function hexadecimal = sha256_file(path)
%SHA256_FILE Hash raw file bytes. MATLAB Online includes a Java runtime.
fid = fopen(path, 'rb');
assert(fid ~= -1, 'Cannot open file for SHA-256: %s', path);
cleanup = onCleanup(@() fclose(fid));
bytes = fread(fid, Inf, '*uint8');
digest = java.security.MessageDigest.getInstance('SHA-256');
digest.update(bytes);
raw = typecast(digest.digest(), 'uint8');
hexadecimal = lower(reshape(dec2hex(raw,2)', 1, []));
end
