# What the mark looks like

Screenshots of the page "Watch a neural network write" and the output of `find_watermark.py`, on the network released here
(`rete.bin`, SHA-256 `eb7931333e45fa2df1c46f6146d35fea3e7fb00c50bc8e458c527c5417cb8113`). Sections 1 to 4 can be
reproduced with the files of this repository (the page needs a local web server, for example `python3 -m http.server`);
section 5 summarises measurements reported in the paper.

## 0. The drawing: our logo, written into the network

The mark is drawn from the line of the Particle Software logo, stylised as a wave on the 32 x 32 grid of the 1,024
neurons of sheet 1:

![The Particle Software logo](demo/0_particle_software_logo.png)

![The drawing written into sheet 1: dark blue = logo neurons, light blue = outline](demo/0_drawing_in_sheet1.png)

Each square is one neuron: dark blue, the 108 logo neurons; light blue, the 148 outline neurons around them. Section 4
shows the same drawing read back from the weights by `find_watermark.py` and printed as ASCII art (`#` logo, `+`
outline, `.` other neurons).

## 1. The released network: mark found, signature valid

After pressing **"Is there a watermark in this neural network?"** the page colours the mark on sheet 1: 108 dark blue
neurons that can never fire (the logo) and 148 light blue neurons around them (the outline). The browser checks the
digital signature written inside the logo neurons against our public key. This means something only if the key's
fingerprint matches the one published at https://particlesoftware.eu/keys/: a copy of the page could carry another key.

![The released network: mark shown, signature valid](demo/1_signed.png)

## 2. The same network with one bit changed

One bit of one weight changed, out of about 80 million bits. The mark is still there, but the signature no longer
matches: any change to the weights, to the index or to the seal numbers breaks it.

![One bit changed: the signature does not match](demo/2_one_bit_changed.png)

To make this copy yourself:

```
python3 -c "b=bytearray(open('rete.bin','rb').read()); b[1000001]^=1; open('changed.bin','wb').write(b)"
python3 find_watermark.py rete.json changed.bin
```

## 3. The same network without the signature

The drawing is there but there is no signature, so it proves nothing: anyone can draw this mark into any network. Only
we can add a valid signature.

![No signature](demo/3_no_signature.png)

To make this copy yourself (it sets the 64 seal numbers of every logo row to zero):

```
python3 -c "
import json, numpy as np
J = json.load(open('rete.json')); a = np.fromfile('rete.bin', dtype='<f2'); w = J['b.0.ff.0.weight']; b = J['b.0.ff.0.bias']
W = a[w['offset']:w['offset'] + w['n']].reshape(1024, 256).astype(np.float32); B = a[b['offset']:b['offset'] + 1024].astype(np.float32)
for i in np.where(B / np.linalg.norm(W, axis=1) < -20)[0]: a[w['offset'] + i * 256 + 128:w['offset'] + i * 256 + 192] = 0
a.tofile('unsigned.bin')"
python3 find_watermark.py rete.json unsigned.bin
```

## 4. From the command line

`python3 find_watermark.py` (only numpy needed) finds the same mark, reads the trained identifier and checks the
signature. The grid below is ASCII art: the drawing of section 0, read back from the weights alone and printed with one
character per neuron (output shortened: sheets 3-6 and the empty rows of the grid omitted):

```
sheet 1: logo  108 neurons, outline  148 neurons
sheet 2: logo    0 neurons, outline    0 neurons
...
sheet 1  (# logo, + outline, . other neurons)

.................++++...........
................++##+...........
...............++###++..........
..............++##+##+..........
..............+##++##+..........
..............+##++##+..........
..............+##++##+..........
.............++##++##++.........
.............+##++++##+.........
......++++++.+##+..+##+.........
...++++####+.+##+..+##+.........
.+++#######+.+##+..+##++........
.+#####++##+++##+..++##+....+++.
.+##++++++##+##++...+##+...++#+.
.++++....+##+##+....+##++.++##+.
.........+##+##+....++##+++##++.
.........++###++.....+##++###+..
..........+###+......++#####++..
..........++#++.......+###+++...
...........+++........+++++.....

trained identifier: 20261231 (read from the 148 outline neurons; weakest bit 0.78 of the average bit; a network that never carried one reads a random number, usually with a weak bit near 0)

public key: c9617e11403754eef18f51af37edc32dd6695dd8780106f5844af98acd18ee1d
key fingerprint (SHA-256 of the key): 655bb660a4772aa77cd074feed273b3193abe506452be8851d39c5626f8f71ff
seal: VALID, signed with the key above (Particle Software, if the fingerprint matches https://particlesoftware.eu/keys/)
```

## 5. The trained identifier after the network changes

The signature covers only this exact file. The trained identifier (20261231) is read with a public sign pattern
(`ID_PATTERN`). In our tests it survived fine-tuning and simulated compression, so a modified copy can often be linked
back to this file. Bits of 20261231 read correctly, out of 32 (conditions in the paper, section 4.3):

| Network | Bits read |
|---|---|
| Released file | 32 |
| After a short fine-tuning (200 steps) | 32 |
| After a heavy fine-tuning (3,000 steps; the network was visibly damaged, held-out loss 0.660 to 0.907, and the outline is no longer detected) | 32 |
| After a simulated 4-bit compression of the weight matrices (not a real quantised file) | 32 |
| Neurons reordered and inputs rescaled, then a short fine-tuning | 26 to 29: linked, not identified exactly |
| Read with a wrong pattern (control) | 12 (chance) |
| Networks that never carried it (control) | 19 to 22 (chance) |

Except the first row, these readings were made with the paper's code, using the outline positions known from the
original file; `find_watermark.py` alone would not find them after heavy fine-tuning or reordering.

On a copy, the identifier only points to the original file: it gives no guarantee that the network is genuine. Only a
valid signature does that, and only for the exact file.

## What this does not show

The drawing and the identifier can be removed or changed by someone who knows the construction; the paper lists the
attacks with measurements. What cannot be done without our private key is a valid signature, under our published key,
on a file we did not sign.
