"""Make a strided reference .f32 from a full phone dump (the out.bin that benchmark_model --output_filepath writes:
6 float32 tensors concatenated in interpreter output order, as in scripts/bench/p1_phone_arm_common.py).
usage: python ref_from_dump.py out.bin MODEL_STEM IMG_STEM OUTDIR   -> OUTDIR/MODEL_STEM__img_IMG_STEM.f32"""
import sys, pathlib, numpy as np
f, m, i, o = sys.argv[1:5]; d = np.fromfile(f, "<f4")
pathlib.Path(o).mkdir(exist_ok=True); d[::61].tofile(pathlib.Path(o) / f"{m}__img_{i}.f32")
