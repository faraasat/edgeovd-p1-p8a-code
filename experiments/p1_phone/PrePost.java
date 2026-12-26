import android.graphics.*; import java.io.*; import java.nio.*; import java.nio.file.*; import java.util.*;
/** Times the work around the network on the phone, one thread. Run by prepost.py with app_process. args: DIR passes ORDER(levels, e.g. b20,c80,...) */
public class PrePost {
  static final int S = 640; static float[] dfl = new float[16];
  static boolean[] chw; // levels stored as classes x height x width
  static float[][] load(File f, int[][] sh) throws Exception { FloatBuffer b = ByteBuffer.wrap(Files.readAllBytes(f.toPath())).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); float[][] o = new float[sh.length][];
    for (int i = 0; i < sh.length; i++) { o[i] = new float[sh[i][0] * sh[i][0] * sh[i][1]]; b.get(o[i]); if (chw[i]) { int g = sh[i][0] * sh[i][0], c = sh[i][1]; float[] t = new float[g * c]; for (int k = 0; k < c; k++) for (int a = 0; a < g; a++) t[a * c + k] = o[i][k * g + a]; o[i] = t; } } if (b.hasRemaining()) throw new Exception("size " + f); return o; }
  static float[] box(float[] b, int cell, int g) { float st = S / (float) g, x = cell % g + .5f, y = cell / g + .5f; float[] r = new float[4];
    for (int s = 0; s < 4; s++) { float mx = -1e9f, z = 0, e = 0; int o = cell * 64 + s * 16; for (int k = 0; k < 16; k++) mx = Math.max(mx, b[o + k]); for (int k = 0; k < 16; k++) { float v = (float) Math.exp(b[o + k] - mx); z += v; e += v * k; } r[s] = e / z; }
    return new float[]{(x - r[0]) * st, (y - r[1]) * st, (x + r[2]) * st, (y + r[3]) * st}; }
  static int[] tail(float[][] o, int[][] sh, float thr) { float lt = (float) Math.log(thr / (1 - thr)); ArrayList<float[]> c = new ArrayList<>();
    for (int i = 0; i < sh.length; i++) if (sh[i][1] == 80) { int g = sh[i][0], j = 0; while (sh[j][0] != g || sh[j][1] != 64) j++; float[] cl = o[i];
      for (int a = 0; a < g * g; a++) { float[] bx = null; for (int k = 0; k < 80; k++) { float v = cl[a * 80 + k]; if (v > lt) { if (bx == null) bx = box(o[j], a, g); c.add(new float[]{(float) (1 / (1 + Math.exp(-v))), k, bx[0], bx[1], bx[2], bx[3]}); } } } }
    c.sort((p, q) -> Float.compare(q[0], p[0])); int n = Math.min(3000, c.size()); boolean[] dead = new boolean[n]; int kept = 0;
    for (int i = 0; i < n && kept < 300; i++) { if (dead[i]) continue; kept++; float[] p = c.get(i); float ap = (p[4] - p[2]) * (p[5] - p[3]);
      for (int j = i + 1; j < n; j++) { if (dead[j]) continue; float[] q = c.get(j); if (q[1] != p[1]) continue; float w = Math.min(p[4], q[4]) - Math.max(p[2], q[2]), h = Math.min(p[5], q[5]) - Math.max(p[3], q[3]);
        if (w > 0 && h > 0) { float in = w * h; if (in / (ap + (q[4] - q[2]) * (q[5] - q[3]) - in) > .7f) dead[j] = true; } } }
    return new int[]{c.size(), kept}; }
  public static void main(String[] a) throws Exception { File d = new File(a[0]); int passes = Integer.parseInt(a[1]); String[] L = a[2].split(","); int[][] sh = new int[L.length][]; chw = new boolean[L.length];
    for (int i = 0; i < L.length; i++) { sh[i] = new int[]{Integer.parseInt(L[i].substring(1)), Character.toLowerCase(L[i].charAt(0)) == 'b' ? 64 : 80}; chw[i] = Character.isUpperCase(L[i].charAt(0)); }
    File[] im = d.listFiles((x, n) -> n.endsWith(".jpg")); Arrays.sort(im); Bitmap lb = Bitmap.createBitmap(S, S, Bitmap.Config.ARGB_8888); int[] px = new int[S * S]; float[] f = new float[S * S * 3]; float[] lut = new float[256]; for (int i = 0; i < 256; i++) lut[i] = i / 255f;
    FloatBuffer in = ByteBuffer.allocateDirect(S * S * 12).order(ByteOrder.nativeOrder()).asFloatBuffer(); Paint p = new Paint(Paint.FILTER_BITMAP_FLAG);
    for (int pass = -2; pass < passes; pass++) for (File g : im) { byte[] raw = Files.readAllBytes(g.toPath()); long t0 = System.nanoTime(); Bitmap b = BitmapFactory.decodeByteArray(raw, 0, raw.length); long t1 = System.nanoTime();
      float r = Math.min(S / (float) b.getWidth(), S / (float) b.getHeight()); int w = Math.round(b.getWidth() * r), h = Math.round(b.getHeight() * r), ox = (S - w) / 2, oy = (S - h) / 2; Canvas c = new Canvas(lb); c.drawColor(0xff727272); c.drawBitmap(b, null, new Rect(ox, oy, ox + w, oy + h), p);
      lb.getPixels(px, 0, S, 0, 0, S, S); for (int i = 0, k = 0; i < px.length; i++) { int v = px[i]; f[k++] = lut[v >> 16 & 255]; f[k++] = lut[v >> 8 & 255]; f[k++] = lut[v & 255]; } in.rewind(); in.put(f); long t2 = System.nanoTime();
      File of = new File(g.getPath().replace(".jpg", ".out")); if (pass == -2 && !of.exists()) { FileOutputStream s = new FileOutputStream(g.getPath().replace(".jpg", ".in")); ByteBuffer q = ByteBuffer.allocate(f.length * 4).order(ByteOrder.LITTLE_ENDIAN); q.asFloatBuffer().put(f); s.write(q.array()); s.close(); }
      if (!of.exists()) continue; float[][] o = load(of, sh); long t3 = System.nanoTime(); int[] n1 = tail(o, sh, .001f); long t4 = System.nanoTime(); int[] n2 = tail(o, sh, .25f); long t5 = System.nanoTime();
      if (pass >= 0) System.out.printf(Locale.US, "ROW %s %d %.3f %.3f %.3f %.3f %d %d %d %d%n", g.getName(), pass, (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t4 - t3) / 1e6, (t5 - t4) / 1e6, n1[0], n1[1], n2[0], n2[1]); }
  } }
