package kuroha.xrnix.translate

import android.content.Context
import android.content.ContextWrapper
import android.content.SharedPreferences
import android.graphics.Bitmap
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.common.sdkinternal.MlKitContext
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.TranslatorOptions
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions
import com.google.mlkit.vision.text.japanese.JapaneseTextRecognizerOptions
import com.google.mlkit.vision.text.korean.KoreanTextRecognizerOptions
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit

/**
 * Wraps the companion APK's createPackageContext() so ML Kit sees:
 * - Non-null getApplicationContext() (createPackageContext returns null otherwise)
 * - Add-on APK's assets, resources, classLoader, and nativeLibraryDir (for bundled OCR models & .so)
 * - Host app's writable filesDir/cacheDir/SharedPreferences (for offline model downloads & caches)
 */
private class AddonAppContext(
	addonContext: Context,
	private val hostContext: Context,
) : ContextWrapper(addonContext) {

	override fun getApplicationContext(): Context = this

	override fun getFilesDir(): File = hostContext.filesDir

	override fun getCacheDir(): File = hostContext.cacheDir

	override fun getNoBackupFilesDir(): File = hostContext.noBackupFilesDir

	override fun getCodeCacheDir(): File = hostContext.codeCacheDir

	override fun getDir(name: String?, mode: Int): File = hostContext.getDir(name, mode)

	override fun getDatabasePath(name: String?): File = hostContext.getDatabasePath(name)

	override fun getSharedPreferences(name: String?, mode: Int): SharedPreferences =
		hostContext.getSharedPreferences(name, mode)

	override fun openFileOutput(name: String?, mode: Int): FileOutputStream =
		hostContext.openFileOutput(name, mode)

	override fun openFileInput(name: String?): FileInputStream =
		hostContext.openFileInput(name)

	override fun deleteFile(name: String?): Boolean = hostContext.deleteFile(name)
}

/**
 * Reflection entry point loaded by Kuroha via createPackageContext().
 * Uses only standard Android/JDK types across the classloader boundary.
 */
object TranslateAddonEntry {

	const val API_VERSION = 2

	@Volatile
	private var initialized = false

	private var jaRecognizer: TextRecognizer? = null
	private var koRecognizer: TextRecognizer? = null
	private var zhRecognizer: TextRecognizer? = null
	private var enRecognizer: TextRecognizer? = null

	private fun ensureInit(hostContext: Context, addonContext: Context) {
		if (initialized) return
		synchronized(this) {
			if (initialized) return
			val wrapped = AddonAppContext(addonContext, hostContext.applicationContext ?: hostContext)
			MlKitContext.initializeIfNeeded(wrapped)
			initialized = true
		}
	}

	private fun getRecognizer(hostContext: Context, addonContext: Context, script: String): TextRecognizer {
		ensureInit(hostContext, addonContext)
		return synchronized(this) {
			when (script) {
				"ja" -> jaRecognizer ?: TextRecognition.getClient(
					JapaneseTextRecognizerOptions.Builder().build(),
				).also { jaRecognizer = it }

				"ko" -> koRecognizer ?: TextRecognition.getClient(
					KoreanTextRecognizerOptions.Builder().build(),
				).also { koRecognizer = it }

				"zh" -> zhRecognizer ?: TextRecognition.getClient(
					ChineseTextRecognizerOptions.Builder().build(),
				).also { zhRecognizer = it }

				else -> enRecognizer ?: TextRecognition.getClient(
					TextRecognizerOptions.DEFAULT_OPTIONS,
				).also { enRecognizer = it }
			}
		}
	}

	@JvmStatic
	fun getApiVersion(): Int = API_VERSION

	/**
	 * Runs on-device ML Kit V2 OCR for the given script ("ja", "ko", "zh", "en") and returns a
	 * JSON array of line-level detections: [{"l":int,"t":int,"r":int,"b":int,"text":string}].
	 */
	@JvmStatic
	fun recognizeLinesJson(
		hostContext: Context,
		addonContext: Context,
		bitmap: Bitmap,
		script: String,
	): String {
		val recognizer = getRecognizer(hostContext, addonContext, script)
		val image = InputImage.fromBitmap(bitmap, 0)
		val visionText = Tasks.await(recognizer.process(image), 25, TimeUnit.SECONDS)
		val out = JSONArray()
		for (block in visionText.textBlocks) {
			if (block.lines.isEmpty()) {
				val box = block.boundingBox ?: continue
				val t = block.text.trim()
				if (t.isNotEmpty()) {
					out.put(
						JSONObject().apply {
							put("l", box.left)
							put("t", box.top)
							put("r", box.right)
							put("b", box.bottom)
							put("text", t)
						},
					)
				}
			} else {
				for (line in block.lines) {
					val box = line.boundingBox ?: continue
					val t = line.text.trim()
					if (t.isNotEmpty()) {
						out.put(
							JSONObject().apply {
								put("l", box.left)
								put("t", box.top)
								put("r", box.right)
								put("b", box.bottom)
								put("text", t)
							},
						)
					}
				}
			}
		}
		return out.toString()
	}

	/**
	 * Runs on-device ML Kit offline translation on a JSON array of source strings and returns
	 * a JSON array of translated strings.
	 */
	@JvmStatic
	fun translateOfflineJson(
		hostContext: Context,
		addonContext: Context,
		textsJson: String,
		srcLangCode: String,
		dstLangCode: String,
	): String {
		ensureInit(hostContext, addonContext)
		val input = JSONArray(textsJson)
		val src = TranslateLanguage.fromLanguageTag(srcLangCode) ?: TranslateLanguage.JAPANESE
		val dst = TranslateLanguage.fromLanguageTag(dstLangCode) ?: TranslateLanguage.ENGLISH
		val options = TranslatorOptions.Builder()
			.setSourceLanguage(src)
			.setTargetLanguage(dst)
			.build()
		val client = Translation.getClient(options)
		try {
			val conditions = DownloadConditions.Builder().build()
			Tasks.await(client.downloadModelIfNeeded(conditions), 90, TimeUnit.SECONDS)
			val out = JSONArray()
			for (i in 0 until input.length()) {
				val item = input.optString(i, "")
				val translated = if (item.isBlank()) {
					item
				} else {
					runCatching {
						Tasks.await(client.translate(item), 15, TimeUnit.SECONDS).trim()
					}.getOrDefault(item)
				}
				out.put(translated.ifBlank { item })
			}
			return out.toString()
		} finally {
			client.close()
		}
	}
}
