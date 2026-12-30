# Kernel visualization

Interactive, to-scale diagrams of the kernels in this repo. Open `index.html` in a browser: no build step, no server
(only the fonts come from the network, with local fallbacks).

| File | Content |
|---|---|
| `index.html`, `style.css` | page shell and the colour code (warps, mma subtiles, chunks, copies, stages, selected thread) |
| `lib.js` | drawing toolkit: squared-paper figure with scale label, pipeline, 128 B memory lines, `cp.async` ownership, register fragments |
| `app.js` | tabs, parameter buttons (only valid configurations), sliders, saved state |
| `kernels/k10.js` | `src/1_gemm/kernels/10_mma_ptx.cuh` |
| `kernels/flash_attention.js` | `src/2_layer/flash_attn.cuh` |
| `test.js` | `node test.js`: checks the index maps against a simulation of `ldmatrix` and `mma.sync` |

## Add a kernel

Create `kernels/<name>.js`, add its `<script>` to `index.html` before `app.js`, and call `KV.register({...})` with:

* `id`, `tab`, `title`, `intro`, `html`: texts and the sections, with one empty `<div id>` per figure
* `colors`: constant name -> colour name in `style.css`; captions are coloured automatically
* `params`, `defaults`, `presets`, `presetName`: compile-time parameters and the configurations used in the repo
* `derive(c)`: derived constants, same names as in the code; `ok(d)`: the kernel's `static_assert`s and limits
* `sel`, `max(d, s)`: sliders and their upper bounds
* `draw(d, s)`: fills the figures. Coordinates are in grid squares; `data-set="name:value"` makes an element clickable

Conventions: name dimensions with the constant from the code (`BM×BN`), use numbers only for sizes fixed by the
hardware (16×8 subtiles, 16 B chunks, 128 B lines), and give every figure its scale.
