"""Seal a network with your own key: an Ed25519 signature written into the unused weights of the logo neurons.

Three commands, plain Python 3 with numpy, nothing else to install:

    python3 seal_network.py new-key my_private_key.pem          make your key pair (once)
    python3 seal_network.py public-key my_private_key.pem       print your public key and its fingerprint
    python3 seal_network.py seal my_private_key.pem rete.json rete.bin rete_sealed.bin

The key file is a standard PEM (PKCS#8) Ed25519 private key: keys made with
`openssl genpkey -algorithm ed25519` work too, and keys made here work with openssl.
The network must already carry the logo (dead neurons in layer 1, see find_watermark.py).

What gets signed, exactly as find_watermark.py checks it: a fixed line naming the seal version and the
architecture, the SHA-256 of rete.json as it is, and the SHA-256 of the weights with the seal area
(components 128-191 of every logo row) set to zero. The same 64 signature bytes are then written into
every logo row, one byte b per number, as (2b - 255) / 8192. The network computes exactly the same
afterwards: those neurons never fire and their output weights are zero.
Your private key never leaves your computer. (The signing code is plain Python and not constant-time;
that is fine on your own computer, do not run it as a service for others.)
"""
import base64, hashlib, json, os, sys
import numpy as np

PREFIX = b"particlesoftware.eu network seal v2\nbyte-gpt L6 D256 H8 FF1024 gelu\n"
COLS = np.arange(128, 192)
PKCS8_HEAD = bytes.fromhex("302e020100300506032b657004220420")   # DER header of an Ed25519 private key

# Ed25519 (RFC 8032, section 5.1), plain Python.
_p = 2**255 - 19
_q = 2**252 + 27742317777372353535851937790883648493
_d = -121665 * pow(121666, _p - 2, _p) % _p
def _add(P, Q):
    A = (P[1] - P[0]) * (Q[1] - Q[0]) % _p; B = (P[1] + P[0]) * (Q[1] + Q[0]) % _p
    C = 2 * P[3] * Q[3] * _d % _p; D = 2 * P[2] * Q[2] % _p
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % _p, G * H % _p, F * G % _p, E * H % _p)
def _mul(s, P):
    Q = (0, 1, 1, 0)
    while s > 0:
        if s & 1: Q = _add(Q, P)
        P = _add(P, P); s >>= 1
    return Q
def _compress(P):
    zi = pow(P[2], _p - 2, _p); x = P[0] * zi % _p; y = P[1] * zi % _p
    return (y | ((x & 1) << 255)).to_bytes(32, "little")
_gy = 4 * pow(5, _p - 2, _p) % _p
_gx2 = (_gy * _gy - 1) * pow(_d * _gy * _gy + 1, _p - 2, _p) % _p
_gx = pow(_gx2, (_p + 3) // 8, _p)
if (_gx * _gx - _gx2) % _p: _gx = _gx * pow(2, (_p - 1) // 4, _p) % _p
if _gx & 1: _gx = _p - _gx
_G = (_gx, _gy, 1, _gx * _gy % _p)
def _secret(seed):
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little"); a &= (1 << 254) - 8; a |= 1 << 254
    return a, h[32:]
def public_key(seed):
    return _compress(_mul(_secret(seed)[0], _G))
def sign(seed, msg):
    a, prefix = _secret(seed); A = _compress(_mul(a, _G))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % _q
    R = _compress(_mul(r, _G))
    k = int.from_bytes(hashlib.sha512(R + A + msg).digest(), "little") % _q
    return R + ((r + k * a) % _q).to_bytes(32, "little")

def read_key(path):
    try:
        text = open(path, encoding="ascii").read()
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"cannot read the key file {path}: {e}")
    if "ENCRYPTED" in text:
        sys.exit(f"{path} is password-protected; make a decrypted copy first: openssl pkey -in {path} -out plain.pem")
    lines = text.replace("\r", "").split("\n")
    try:
        start = lines.index("-----BEGIN PRIVATE KEY-----"); end = lines.index("-----END PRIVATE KEY-----")
        der = base64.b64decode("".join(lines[start + 1:end]), validate=True)
    except (ValueError, base64.binascii.Error):
        sys.exit(f"{path} is not a PEM private key (it should start with -----BEGIN PRIVATE KEY-----)")
    if len(der) != 48 or der[:16] != PKCS8_HEAD:
        sys.exit(f"{path} is not an Ed25519 private key")
    return der[16:]

def cmd_new_key(path):
    if os.path.exists(path):
        sys.exit(f"{path} already exists: not overwriting a key")
    seed = os.urandom(32)
    pem = "-----BEGIN PRIVATE KEY-----\n" + base64.b64encode(PKCS8_HEAD + seed).decode() + "\n-----END PRIVATE KEY-----\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)   # readable only by you
    with os.fdopen(fd, "w") as f: f.write(pem)
    print(f"private key written to {path} (keep it secret, keep a backup)")
    cmd_public_key(path)

def cmd_public_key(path):
    pub = public_key(read_key(path))
    print(f"public key (use this with --key): {pub.hex()}")
    print(f"fingerprint (to compare, not for --key): {hashlib.sha256(pub).hexdigest()}")

def load(index_path, weights_path):
    try:
        index_bytes = open(index_path, "rb").read(); index = json.loads(index_bytes)
        data = open(weights_path, "rb").read()
    except (OSError, ValueError) as e:
        sys.exit(f"cannot read the network files: {e}")
    pos = 0
    for e in sorted(index.values(), key=lambda e: e["offset"]):
        if e["offset"] != pos or e["n"] != int(np.prod(e["shape"])): sys.exit("the index is not a contiguous index of the weights")
        pos += e["n"]
    if len(data) != 2 * pos: sys.exit("the weights file does not have the size the index describes")
    for name in ("b.0.ff.0.weight", "b.0.ff.0.bias", "b.0.ff.2.weight"):
        if name not in index: sys.exit(f"the index has no tensor {name}: not a network of this kind")
    return index_bytes, index, np.frombuffer(data, dtype="<u2").copy()

def logo_rows(index, raw):
    e = index["b.0.ff.0.weight"]
    w = raw[e["offset"]:e["offset"] + e["n"]].reshape(e["shape"])               # a view: changes go into raw
    eb = index["b.0.ff.0.bias"]
    bias = raw[eb["offset"]:eb["offset"] + eb["n"]].view("<f2").astype(np.float32)
    norm = np.linalg.norm(w.view("<f2").astype(np.float32), axis=1)
    return w, bias, norm, np.where((norm > 0) & (bias / np.maximum(norm, 1e-30) < -20))[0]

def cmd_seal(key_path, index_path, weights_in, weights_out):
    seed = read_key(key_path)
    for other in (key_path, index_path, weights_in):
        if os.path.exists(weights_out) and os.path.samefile(weights_out, other):
            sys.exit(f"the output {weights_out} is one of the input files: choose a new file name")
    if os.path.exists(weights_out):
        sys.exit(f"{weights_out} already exists: not overwriting it, choose a new file name")
    index_bytes, index, raw = load(index_path, weights_in)
    w, bias, norm, logo = logo_rows(index, raw)
    if not len(logo):
        sys.exit("no logo neurons found: there is nowhere to write the seal")
    e2 = index["b.0.ff.2.weight"]
    w2 = raw[e2["offset"]:e2["offset"] + e2["n"]].reshape(e2["shape"])
    if w2[:, logo].view("<f2").astype(np.float32).any():
        sys.exit("the logo neurons' output weights are not zero: sealing would change what the network computes")
    w[np.ix_(logo, COLS)] = 0
    msg = PREFIX + hashlib.sha256(index_bytes).digest() + hashlib.sha256(raw.tobytes()).digest()
    sig = sign(seed, msg)
    code = ((2 * np.frombuffer(sig, dtype=np.uint8).astype(np.float32) - 255) / 8192).astype("<f2").view("<u2")
    w[np.ix_(logo, COLS)] = code[None, :]
    # the checker finds the logo rows again on the sealed weights: they must be exactly the same rows
    _, _, _, again = logo_rows(index, raw)
    if not np.array_equal(again, logo):
        sys.exit("some logo neurons are too close to the detection threshold: the seal would not verify; nothing written")
    fd = os.open(weights_out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f: f.write(raw.tobytes())
    print(f"sealed {len(logo)} logo rows, wrote {weights_out}")
    cmd_public_key(key_path)

commands = {"new-key": (cmd_new_key, 1), "public-key": (cmd_public_key, 1), "seal": (cmd_seal, 4)}
if len(sys.argv) < 2 or sys.argv[1] not in commands or len(sys.argv) - 2 != commands[sys.argv[1]][1]:
    sys.exit(__doc__)
commands[sys.argv[1]][0](*sys.argv[2:])
