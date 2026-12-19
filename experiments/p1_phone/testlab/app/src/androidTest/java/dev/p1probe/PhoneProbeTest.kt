package dev.p1probe

import android.os.Build
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Runs each INT8 .tflite in assets/manifest.json on each uint8 letterboxed image (assets/img_XXX.u8, 640x640x3),
 * input = u8/255f (same float32 arithmetic as the Python pipeline), second input = text embedding (assets/text.bin).
 * Writes, per (model, image): every STRIDE-th float of the concatenated outputs (little-endian f32) + sums.
 * Full dumps (~19.6 MB each) are too large for Test Lab result pulling; AP is NOT computed here (float tail stays off-device).
 */
class PhoneProbeTest {
    private val STRIDE = 61
    private val ctx = InstrumentationRegistry.getInstrumentation().context
    private val out = File("/sdcard/Download/p1_phone").apply { mkdirs() }

    private fun asset(name: String): ByteArray = ctx.assets.open(name).use { it.readBytes() }
    private fun f32(b: ByteArray) = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)

    @Test
    fun runAll() {
        val man = JSONObject(String(asset("manifest.json")))
        val models = man.getJSONArray("models"); val images = man.getJSONArray("images")
        val text = asset("text.bin")
        val threads = man.optInt("threads", 4)
        val info = JSONObject().put("model", Build.MODEL).put("hardware", Build.HARDWARE).put("board", Build.BOARD)
            .put("sdk", Build.VERSION.SDK_INT).put("abis", Build.SUPPORTED_ABIS.joinToString(","))
        if (Build.VERSION.SDK_INT >= 31) info.put("soc", Build.SOC_MANUFACTURER + " " + Build.SOC_MODEL)
        val rows = JSONArray()
        for (mi in 0 until models.length()) {
            val mname = models.getString(mi)
            val mf = File(ctx.cacheDir, mname).also { f -> if (!f.exists()) f.writeBytes(asset(mname)) }
            val interp = Interpreter(mf, Interpreter.Options().setNumThreads(threads)) // XNNPACK on by default
            val nIn = interp.inputTensorCount; val nOut = interp.outputTensorCount
            val imgIdx = (0 until nIn).first { interp.getInputTensor(it).shape().size == 4 }
            val txtIdx = (0 until nIn).first { it != imgIdx }
            for (ii in 0 until images.length()) {
                val iname = images.getString(ii)
                val u8 = asset(iname)
                val inb = ByteBuffer.allocateDirect(u8.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                for (b in u8) inb.putFloat((b.toInt() and 255) / 255f)
                inb.rewind()
                val txb = ByteBuffer.allocateDirect(text.size).order(ByteOrder.nativeOrder()).put(text).also { it.rewind() }
                val ins = arrayOfNulls<Any>(nIn); ins[imgIdx] = inb; ins[txtIdx] = txb
                val outs = HashMap<Int, Any>()
                for (o in 0 until nOut) outs[o] = ByteBuffer.allocateDirect(interp.getOutputTensor(o).numBytes())
                    .order(ByteOrder.nativeOrder())
                val t0 = System.nanoTime()
                interp.runForMultipleInputsOutputs(ins, outs)
                val ms = (System.nanoTime() - t0) / 1e6
                val samp = ByteBuffer.allocate(4 * 120000).order(ByteOrder.LITTLE_ENDIAN)
                val sums = JSONArray()
                for (o in 0 until nOut) {
                    val fb = (outs[o] as ByteBuffer).also { it.rewind() }.asFloatBuffer()
                    var s = 0.0; var ss = 0.0
                    for (k in 0 until fb.limit()) { val v = fb.get(k).toDouble(); s += v; ss += v * v
                        if (k % STRIDE == 0) samp.putFloat(v.toFloat()) }
                    sums.put(JSONObject().put("n", fb.limit()).put("sum", s).put("sumsq", ss))
                }
                val tag = mname.removeSuffix(".tflite") + "__" + iname.removeSuffix(".u8")
                File(out, "$tag.f32").outputStream().use { it.write(samp.array(), 0, samp.position()) }
                rows.put(JSONObject().put("model", mname).put("image", iname).put("ms", ms).put("outputs", sums))
            }
            interp.close()
        }
        File(out, "summary.json").writeText(JSONObject().put("device", info).put("stride", STRIDE)
            .put("threads", threads).put("rows", rows).toString())
    }
}
