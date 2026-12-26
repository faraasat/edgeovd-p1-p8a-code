package dev.p1engine;

import android.app.Activity;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.view.WindowManager;
import java.io.*;
import java.nio.*;
import java.util.*;
import org.json.*;
import org.tensorflow.lite.Interpreter;

/** Runs INT8 detectors and one-operation models with and without XNNPACK. Summary goes to logcat (tag P1ENGINE), the
 *  output files directory and, in a Test Lab game loop, the loop's result file. Raw outputs are stored as the INT8 codes. */
public class Main extends Activity {
    static final String TAG = "P1ENGINE";
    File out;

    byte[] asset(String n) throws IOException {
        try (InputStream i = getAssets().open(n)) { ByteArrayOutputStream b = new ByteArrayOutputStream(); byte[] t = new byte[1 << 16]; int k; while ((k = i.read(t)) > 0) b.write(t, 0, k); return b.toByteArray(); }
    }
    static ByteBuffer direct(int n) { return ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder()); }
    ByteBuffer directAsset(String n) throws IOException { byte[] b = asset(n); ByteBuffer d = direct(b.length); d.put(b); d.rewind(); return d; }

    @Override protected void onCreate(Bundle s) {
        super.onCreate(s); getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        out = new File(getExternalFilesDir(null), "p1"); out.mkdirs();
        new Thread(() -> {
            JSONObject r = new JSONObject();
            try { run(r); } catch (Throwable e) { put(r, "fatal", Log.getStackTraceString(e)); }
            String t = r.toString(); Log.i(TAG, "SUMMARY_CHARS " + t.length());
            for (int i = 0; i < t.length(); i += 3000) Log.i(TAG, "S" + (i / 3000) + " " + t.substring(i, Math.min(t.length(), i + 3000)));
            try (FileOutputStream f = new FileOutputStream(new File(out, "summary.json"))) { f.write(t.getBytes("UTF-8")); } catch (IOException e) { Log.e(TAG, "file", e); }
            Uri u = getIntent().getData();
            if (u != null) try (OutputStream f = getContentResolver().openOutputStream(u)) { f.write(t.getBytes("UTF-8")); } catch (Exception e) { Log.e(TAG, "loop file", e); }
            Log.i(TAG, "DONE"); runOnUiThread(this::finish);
        }).start();
    }
    static void put(JSONObject o, String k, Object v) { try { o.put(k, v); } catch (JSONException e) { throw new RuntimeException(e); } }

    void run(JSONObject R) throws Exception {
        JSONObject man = new JSONObject(new String(asset("manifest.json"), "UTF-8")); long t0 = System.nanoTime();
        put(R, "engine", new String(asset("engine.txt"), "UTF-8").trim()); put(R, "device", Build.MANUFACTURER + " " + Build.MODEL); put(R, "hardware", Build.HARDWARE); put(R, "board", Build.BOARD); put(R, "sdk", Build.VERSION.SDK_INT);
        if (Build.VERSION.SDK_INT >= 31) put(R, "soc", Build.SOC_MANUFACTURER + " " + Build.SOC_MODEL);
        JSONObject ops = new JSONObject(); put(R, "one_op", ops); JSONArray on = man.getJSONArray("one_op");
        for (int i = 0; i < on.length(); i++) { JSONObject o = new JSONObject(); put(ops, on.getString(i), o); for (boolean x : new boolean[]{false, true}) put(o, x ? "xnnpack" : "builtin", oneOp(on.getString(i), x)); }
        Log.i(TAG, "one-op done");
        JSONArray rows = new JSONArray(); put(R, "rows", rows); JSONArray ms = man.getJSONArray("models"), im = man.getJSONArray("images");
        for (boolean xnn : new boolean[]{true, false}) for (int m = 0; m < ms.length(); m++) {
            JSONObject mo = ms.getJSONObject(m); String name = mo.getString("name"), tag = name + (xnn ? "_XNN" : "_OPT"); JSONArray sc = mo.getJSONArray("scale"), zp = mo.getJSONArray("zero");
            Interpreter it = null;
            try {
                it = new Interpreter(directAsset(name + ".tflite"), new Interpreter.Options().setNumThreads(4).setUseXNNPACK(xnn)); it.allocateTensors(); int n = it.getOutputTensorCount();
                if (n != sc.length()) throw new IllegalStateException("outputs " + n);
                for (int k = 0; k < (xnn ? im.length() : man.getInt("n_builtin")); k++) {
                    byte[] u8 = asset(im.getString(k) + ".u8"); ByteBuffer in = direct(u8.length * 4); float[] fa = new float[u8.length]; for (int q = 0; q < u8.length; q++) fa[q] = (u8[q] & 255) / 255f; in.asFloatBuffer().put(fa);
                    Map<Integer, Object> os = new HashMap<>(); ByteBuffer[] ob = new ByteBuffer[n]; for (int o = 0; o < n; o++) { ob[o] = direct(it.getOutputTensor(o).numBytes()); os.put(o, ob[o]); }
                    long a = System.nanoTime(); it.runForMultipleInputsOutputs(new Object[]{in}, os); double t = (System.nanoTime() - a) / 1e6;
                    JSONObject row = new JSONObject(); put(row, "run", tag); put(row, "image", im.getString(k)); put(row, "ms", Math.round(t)); double worst = 0; JSONArray shapes = new JSONArray(); java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-1");
                    try (OutputStream f = new BufferedOutputStream(new FileOutputStream(new File(out, tag + "__" + im.getString(k) + ".i8")), 1 << 20)) {
                        for (int o = 0; o < n; o++) {
                            ob[o].rewind(); FloatBuffer y = ob[o].asFloatBuffer(); float[] v = new float[y.limit()]; y.get(v); byte[] c = new byte[v.length]; double S = sc.getDouble(o); int Z = zp.getInt(o);
                            for (int q = 0; q < v.length; q++) { long z = Math.round(v[q] / S) + Z; double e = Math.abs(v[q] - (z - Z) * S) / S; if (!(e <= worst)) worst = Double.isNaN(e) ? 999 : e; if (z < -128 || z > 127) worst = 999; c[q] = (byte) z; }
                            f.write(c); md.update(c); shapes.put(new JSONArray(it.getOutputTensor(o).shape()));
                        }
                    }
                    StringBuilder h = new StringBuilder(); for (byte b : md.digest()) h.append(String.format("%02x", b)); put(row, "sha", h.substring(0, 12)); put(row, "code_error", worst); if (k == 0) put(row, "shapes", shapes); rows.put(row);
                }
            } catch (Throwable e) { JSONObject row = new JSONObject(); put(row, "run", tag); put(row, "error", String.valueOf(e)); rows.put(row); }
            finally { if (it != null) it.close(); }
            Log.i(TAG, tag + " done " + (System.nanoTime() - t0) / 1000000000L + " s");
        }
        put(R, "total_s", (System.nanoTime() - t0) / 1e9);
    }

    /** Largest and mean difference from exact arithmetic, in output steps. */
    Object oneOp(String n, boolean xnn) {
        Interpreter it = null;
        try {
            it = new Interpreter(directAsset("bmm/" + n + ".tflite"), new Interpreter.Options().setNumThreads(1).setUseXNNPACK(xnn)); it.allocateTensors(); int k = it.getInputTensorCount(); Object[] in = new Object[k];
            for (int i = 0; i < k; i++) in[i] = directAsset("bmm/" + n + (it.getInputTensor(i).name().equals("a") ? ".a" : ".b"));
            byte[] y = asset("bmm/" + n + ".y"); ByteBuffer o = direct(y.length); Map<Integer, Object> os = new HashMap<>(); os.put(0, o); it.runForMultipleInputsOutputs(in, os); int mx = 0; long sum = 0;
            for (int q = 0; q < y.length; q++) { int d = Math.abs(o.get(q) - y[q]); mx = Math.max(mx, d); sum += d; }
            return new JSONArray(new double[]{mx, Math.round(100.0 * sum / y.length) / 100.0});
        } catch (Throwable e) { return "error: " + e; } finally { if (it != null) it.close(); }
    }
}
