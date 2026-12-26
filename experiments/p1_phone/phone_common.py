"""Shared helpers for phone runs with real images: adb, and a small reader for a .tflite file's input and output names and shapes."""
import pathlib, struct, subprocess, tempfile, time
A = str(pathlib.Path.home() / "Library/Android/sdk/platform-tools/adb"); R = "/data/local/tmp/"; W = R + "arm/"
def ready():
    while subprocess.run([A, "get-state"], capture_output=True, text=True).stdout.strip() != "device": time.sleep(5)
def sh(c): ready(); r = subprocess.run([A, "shell", c], capture_output=True, text=True); return r.stdout + r.stderr
def push(src, dst): ready(); subprocess.run([A, "push", str(src), dst], capture_output=True, check=True)
def cat(p): ready(); return subprocess.run([A, "exec-out", "cat", p], capture_output=True).stdout
def io_of(b):
    i32 = lambda p: struct.unpack_from("<i", b, p)[0]; u32 = lambda p: struct.unpack_from("<I", b, p)[0]
    def fld(t, k): v = t - i32(t); o = struct.unpack_from("<H", b, v + 4 + 2 * k)[0] if 4 + 2 * k < struct.unpack_from("<H", b, v)[0] else 0; return t + o if o else None
    ind = lambda p: p + u32(p)
    def vec(p): v = ind(p); return v + 4, u32(v)
    g0, _ = vec(fld(u32(0), 2)); g = ind(g0); tp, _ = vec(fld(g, 0))
    def ten(i):
        t = ind(tp + 4 * i); s, n = vec(fld(t, 0)); q = fld(t, 1); m, l = vec(fld(t, 3))
        return dict(name=b[m:m + l].decode(), pos=m, shape=[i32(s + 4 * j) for j in range(n)], type=b[q] if q else 0)
    def lst(k): p, n = vec(fld(g, k)); return [ten(i32(p + 4 * j)) for j in range(n)]
    return lst(1), lst(2)
def prepare(model):
    """Copy of a model on the phone whose input names hold no ':' (benchmark_model cannot take them). Nothing else changes."""
    b = bytearray(cat(R + model)); ins, outs = io_of(b); assert all(t["type"] == 0 for t in ins + outs), "float inputs and outputs expected"
    for t in ins: n = t["name"].replace(":", "_").encode(); b[t["pos"]:t["pos"] + len(n)] = n; t["name"] = n.decode()
    f = pathlib.Path(tempfile.mkdtemp()) / "m"; f.write_bytes(b); push(f, W + "in_" + model); f.unlink(); return W + "in_" + model, ins, outs
def cmd(path, t, inp, out, flags):
    s = ",".join(map(str, t["shape"])); n = t["name"]
    return f"rm -f {out}; {R}benchmark_model --graph={path} --num_runs=1 --warmup_runs=0 --min_secs=0 --warmup_min_secs=0 --num_threads=4 {flags} --input_layer={n} --input_layer_shape={s} --input_layer_value_files={n}:{inp} --output_filepath={out}"
