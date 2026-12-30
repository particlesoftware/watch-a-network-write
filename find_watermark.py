"""Find the watermark in the weights of the network, the same way the page does.

Usage:  python3 find_watermark.py [--key PUBLIC_KEY_HEX] [rete.json rete.bin]
        (--key checks the seal against another public key, for networks sealed with seal_network.py)
Needs only numpy. Prints, for each of the six sheets, how many neurons belong to the
logo and to its outline, and draws sheet 1 as a 32 x 32 grid.

Logo:    a neuron whose bias is hugely negative compared with its input weights
         (bias / |input weights| < -20). It can never switch on, whatever it reads.
Outline: a neuron whose output weights point exactly opposite to its input weights
         (cosine < -0.99). It writes back the opposite of what it reads.
Identifier: a 32-bit number trained into the outline neurons with a public sign pattern; it identifies
         the network, like a UUID, and follows it through fine-tuning. It proves nothing.
Seal:    an Ed25519 signature written in the unused input weights of the logo neurons
         (components 128-191 of every logo row, the same 64 bytes in every row, one byte per number).
         It signs a fixed line naming the seal version and the architecture, the SHA-256 of rete.json as published and the SHA-256 of
         rete.bin with the seal area set to zero. By default it is checked against the Particle Software
         public key below: compare its fingerprint with the one published at
         https://particlesoftware.eu/keys/ (a copy showing any other key is not ours). With --key it is
         checked against any other public key, for networks sealed with seal_network.py. Any change to the
         weights, the index or the seal numbers makes the check fail.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

args = sys.argv[1:]
other_key = None
if len(args) >= 2 and args[0] == "--key":
    try:
        other_key = bytes.fromhex(args[1])
    except ValueError:
        other_key = b""
    if len(other_key) != 32:
        sys.exit("--key needs the 64 hexadecimal characters of a public key (not the fingerprint)")
    args = args[2:]
if len(args) not in (0, 2):
    sys.exit("usage: python3 find_watermark.py [--key PUBLIC_KEY_HEX] [rete.json rete.bin]")
base = Path(__file__).resolve().parent
idx_path, bin_path = (args[0], args[1]) if len(args) == 2 else (base / "rete.json", base / "rete.bin")
index_bytes = open(idx_path, "rb").read()
index = json.loads(index_bytes)
bin_bytes = open(bin_path, "rb").read()
entries = sorted(index.values(), key=lambda e: e["offset"])
pos = 0
for e in entries:
    if e["offset"] != pos or e["n"] != int(np.prod(e["shape"])): sys.exit("rete.json is not a contiguous index of rete.bin")
    pos += e["n"]
if len(bin_bytes) != 2 * pos: sys.exit("rete.bin does not have the size rete.json describes")
flat = np.frombuffer(bin_bytes, dtype="<f2").astype(np.float32)

def tensor(name):
    e = index[name]
    return flat[e["offset"]:e["offset"] + e["n"]].reshape(e["shape"])

PUBLIC_KEY = bytes.fromhex("c9617e11403754eef18f51af37edc32dd6695dd8780106f5844af98acd18ee1d")
SEAL_PREFIX = b"neural network seal v1\nbyte-gpt L6 D256 H8 FF1024 gelu\n"
SEAL_COLS = slice(128, 192)

# Ed25519 verification (RFC 8032, section 6), plain Python, no libraries.
_p = 2**255 - 19
_q = 2**252 + 27742317777372353535851937790883648493
_d = -121665 * pow(121666, _p - 2, _p) % _p
_sqrt_m1 = pow(2, (_p - 1) // 4, _p)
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
def _equal(P, Q):
    return (P[0] * Q[2] - Q[0] * P[2]) % _p == 0 and (P[1] * Q[2] - Q[1] * P[2]) % _p == 0
def _recover_x(y, sign):
    if y >= _p: return None
    x2 = (y * y - 1) * pow(_d * y * y + 1, _p - 2, _p) % _p
    if x2 == 0: return None if sign else 0
    x = pow(x2, (_p + 3) // 8, _p)
    if (x * x - x2) % _p: x = x * _sqrt_m1 % _p
    if (x * x - x2) % _p: return None
    return _p - x if (x & 1) != sign else x
def _decompress(b):
    y = int.from_bytes(b, "little"); sign = y >> 255; y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % _p)
_gy = 4 * pow(5, _p - 2, _p) % _p; _gx = _recover_x(_gy, 0); _G = (_gx, _gy, 1, _gx * _gy % _p)
def ed25519_verify(public, msg, sig):
    if len(public) != 32 or len(sig) != 64: return False
    A, R = _decompress(public), _decompress(sig[:32]); s = int.from_bytes(sig[32:], "little")
    if A is None or R is None or s >= _q: return False
    h = int.from_bytes(hashlib.sha512(sig[:32] + public + msg).digest(), "little") % _q
    return _equal(_mul(s, _G), _add(R, _mul(h, A)))

for layer in range(6):
    w_in = tensor(f"b.{layer}.ff.0.weight")    # 1024 x 256
    bias = tensor(f"b.{layer}.ff.0.bias")      # 1024
    w_out = tensor(f"b.{layer}.ff.2.weight").T  # 1024 x 256
    n_in = np.linalg.norm(w_in, axis=1)
    n_out = np.linalg.norm(w_out, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logo = (n_in > 0) & (bias / n_in < -20)
        cos = (w_in * w_out).sum(1) / (n_in * n_out)
        outline = ~logo & (n_in > 0) & (n_out > 0) & (cos < -0.99)
    print(f"sheet {layer + 1}: logo {logo.sum():4d} neurons, outline {outline.sum():4d} neurons")
    if layer == 0:
        outline0 = np.where(outline)[0]
        grid = ["".join("#" if logo[r * 32 + c] else ("+" if outline[r * 32 + c] else ".") for c in range(32)) for r in range(32)]

print("\nsheet 1  (# logo, + outline, . other neurons)\n")
print("\n".join(grid))

# The trained identifier: 32 bits, four copies, in components 10-137 of the outline rows, spread by a public sign pattern.
# It identifies the network (like a UUID) and follows it through fine-tuning; it proves nothing (the seal does).
ID_PATTERN = bytes.fromhex("248df190be634c7eaa494aab66e1c63dfc1fb282e393c8c5e1bf8e8ea98109ab")
print()
if len(outline0):
    import hmac
    s = np.array([[1.0 if hmac.new(ID_PATTERN, f"ponte v1 {r} {m}".encode(), hashlib.sha256).digest()[0] & 1 else -1.0
                   for m in range(128)] for r in range(len(outline0))], dtype=np.float32)
    d = (s * tensor("b.0.ff.0.weight")[outline0][:, 10:138]).mean(0).reshape(4, 32).sum(0)
    print(f"trained identifier: {sum(1 << k for k in range(32) if d[k] > 0)} (read from the {len(outline0)} outline neurons;"
          f" weakest bit {np.abs(d).min() / np.abs(d).mean():.2f} of the average bit; a network that never carried one"
          " reads a random number, usually with a weak bit near 0)")
else:
    print("trained identifier: no outline neurons, nothing to read")

# The seal
raw = np.frombuffer(bin_bytes, dtype="<u2")
e = index["b.0.ff.0.weight"]
w1 = flat[e["offset"]:e["offset"] + e["n"]].reshape(e["shape"])
n1 = np.linalg.norm(w1, axis=1)
logo0 = np.where((n1 > 0) & (tensor("b.0.ff.0.bias") / np.maximum(n1, 1e-30) < -20))[0]
print()
if not len(logo0):
    print("seal: no logo neurons, so no seal")
else:
    r1 = raw[e["offset"]:e["offset"] + e["n"]].reshape(e["shape"])
    area = r1[logo0][:, SEAL_COLS]
    codes = (w1[logo0[0], SEAL_COLS] * 8192 + 255) / 2
    sig = bytes(int(c) for c in np.clip(np.rint(codes), 0, 255))
    exact = ((2 * np.frombuffer(sig, dtype=np.uint8).astype(np.float32) - 255) / 8192).astype("<f2").view("<u2")
    if not area.any():
        print("seal: none (the logo is there, but it carries no signature)")
    elif not (area == exact[None, :]).all():
        print("seal: NOT valid (the seal numbers are not one exact signature repeated in every logo row)")
    else:
        masked = raw.copy()
        m1 = masked[e["offset"]:e["offset"] + e["n"]].reshape(e["shape"])
        m1[np.ix_(logo0, np.arange(128, 192))] = 0
        msg = SEAL_PREFIX + hashlib.sha256(index_bytes).digest() + hashlib.sha256(masked.tobytes()).digest()
        key = other_key if other_key is not None else PUBLIC_KEY
        if _decompress(key) is None:
            sys.exit("--key is not a valid Ed25519 public key (did you paste the fingerprint?)")
        ok = ed25519_verify(key, msg, sig)
        print(f"public key: {key.hex()}")
        print(f"key fingerprint (SHA-256 of the key): {hashlib.sha256(key).hexdigest()}")
        owner = "the owner of this key" if other_key else "Particle Software, if the fingerprint matches https://particlesoftware.eu/keys/"
        print(f"seal: VALID, signed with the key above ({owner})" if ok
              else "seal: NOT valid with this key (these weights or this index were not signed with it)")
