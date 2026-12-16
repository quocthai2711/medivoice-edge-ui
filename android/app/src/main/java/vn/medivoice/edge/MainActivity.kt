package vn.medivoice.edge

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.webkit.URLUtil
import android.webkit.ValueCallback
import android.widget.Toast
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.webkit.PermissionRequest
import android.webkit.WebChromeClient
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.ScrollView
import android.widget.TextView
import java.io.File

/**
 * MediVoice on a tablet: full-screen WebView over the in-app server (127.0.0.1:8765), the
 * screen kept on for long sessions. Everything runs on the tablet; nothing goes online.
 */
class MainActivity : Activity() {
    private var web: WebView? = null
    private var pendingCamera: PermissionRequest? = null
    private var fileCallback: ValueCallback<Array<Uri>>? = null

    companion object {
        private const val PORT = 8765
        private const val REQ_CAMERA = 2
        private const val REQ_FILE = 3
        private const val REQ_BLE = 4
        private var engine: Engine? = null
        private var server: Server? = null
        private var ble: Ble? = null
    }

    @Volatile private var bleAnswer: CountDownLatch? = null

    /** From a server thread: asks for "Nearby devices" (Android 12+) or location (older) and
     *  waits for the answer. True when Bluetooth may be used. */
    private fun requestBlePermissions(): Boolean {
        val perms = if (android.os.Build.VERSION.SDK_INT >= 31) {
            arrayOf(Manifest.permission.BLUETOOTH_SCAN, Manifest.permission.BLUETOOTH_CONNECT)
        } else {
            arrayOf(Manifest.permission.ACCESS_FINE_LOCATION)
        }
        fun granted() = perms.all { checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED }
        if (granted()) return true
        val latch = CountDownLatch(1)
        bleAnswer = latch
        runOnUiThread { requestPermissions(perms, REQ_BLE) }
        latch.await(90, TimeUnit.SECONDS)
        return granted()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val models = Models(File(getExternalFilesDir(null), "models"))
        val missing = models.missing()
        if (missing.isNotEmpty()) {
            showMissing(models, missing)
            return
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
        }
        if (engine == null) {
            val e = Engine(models)
            engine = e
            // Sign examples taught on this tablet stay in app-private storage (body movement data).
            val sign = SignApi(models.root, File(filesDir, "sign_templates"))
            val b = Ble(applicationContext)
            ble = b
            // Học + Sức khỏe: the laptop's Python, started in the background (about a second).
            val py = PyBridge(applicationContext, e, b).also { it.start() }
            server = Server(assets, e, sign, py, PORT).also { it.start(30_000, false) }
            e.warmUp()
        }
        // Bluetooth permissions are asked by whichever activity is on screen when a scan starts.
        ble?.ensurePermission = { requestBlePermissions() }
        showWeb()
    }

    @SuppressLint("SetJavaScriptEnabled")
    private fun showWeb() {
        WebView.setWebContentsDebuggingEnabled(true)
        val w = WebView(this)
        w.setBackgroundColor(Color.parseColor("#EDF2F8"))
        w.settings.javaScriptEnabled = true
        w.settings.domStorageEnabled = true
        w.settings.mediaPlaybackRequiresUserGesture = false
        w.settings.textZoom = 100
        w.webViewClient = object : WebViewClient() {}
        w.webChromeClient = object : WebChromeClient() {
            // The Người Điếc screen opens the camera with getUserMedia. Only our own page gets it,
            // and only the camera: the microphone is recorded natively (Audio.kt).
            override fun onPermissionRequest(request: PermissionRequest) {
                runOnUiThread {
                    val ours = request.origin?.host == "127.0.0.1" && request.origin?.port == PORT
                    if (!ours || PermissionRequest.RESOURCE_VIDEO_CAPTURE !in request.resources) {
                        request.deny()
                    } else if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                        request.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE))
                    } else {
                        pendingCamera?.deny()
                        pendingCamera = request
                        requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
                    }
                }
            }

            override fun onPermissionRequestCanceled(request: PermissionRequest) {
                if (pendingCamera === request) pendingCamera = null
            }

            // <input type="file">: Học (import a learner profile), Sức khỏe (a photo of the
            // BP monitor instead of the live camera).
            override fun onShowFileChooser(view: WebView, callback: ValueCallback<Array<Uri>>, params: FileChooserParams): Boolean {
                fileCallback?.onReceiveValue(null)
                fileCallback = callback
                return try {
                    @Suppress("DEPRECATION") startActivityForResult(params.createIntent(), REQ_FILE)
                    true
                } catch (_: ActivityNotFoundException) {
                    fileCallback = null
                    false
                }
            }
        }
        // <a href="/api/..." download> (Học: export a learner profile): saved to Downloads/MediVoice.
        w.setDownloadListener { url, _, contentDisposition, mimeType, _ ->
            Thread({ saveDownload(url, contentDisposition, mimeType) }, "download").start()
        }
        w.loadUrl("http://127.0.0.1:$PORT/")
        web = w
        setContentView(w)
        immersive()
    }

    private fun showMissing(models: Models, missing: List<String>) {
        val t = TextView(this)
        t.setPadding(48, 48, 48, 48)
        t.textSize = 18f
        t.setTextColor(Color.parseColor("#13203A"))
        t.gravity = Gravity.START
        t.text = buildString {
            append("MediVoice cần chép model vào máy tính bảng (một lần).\n\n")
            append("Thư mục: ${models.root.absolutePath}\n\n")
            append("Còn thiếu:\n")
            missing.forEach { append("  • $it\n") }
            append("\nTrên laptop chạy: android\\push_models.ps1 (cáp USB, bật Gỡ lỗi USB), rồi mở lại app.")
        }
        setContentView(ScrollView(this).apply { addView(t); setBackgroundColor(Color.WHITE) })
    }

    /** Full screen (bars come back with a swipe). Only once the window has its content view. */
    private fun immersive() {
        if (android.os.Build.VERSION.SDK_INT < 30 || window.peekDecorView() == null) return
        try {
            window.insetsController?.let {
                it.hide(WindowInsets.Type.systemBars())
                it.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            }
        } catch (_: Exception) {
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) immersive()
    }

    /** Only files from our own server; written with MediaStore (no storage permission needed). */
    private fun saveDownload(url: String, contentDisposition: String?, mimeType: String?) {
        val name = URLUtil.guessFileName(url, contentDisposition, mimeType)
        val message = try {
            if (Uri.parse(url).host != "127.0.0.1") throw IllegalArgumentException("not ours")
            val bytes = (URL(url).openConnection() as HttpURLConnection).run {
                try { inputStream.use { it.readBytes() } } finally { disconnect() }
            }
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, name)
                put(MediaStore.Downloads.MIME_TYPE, mimeType ?: "application/octet-stream")
                put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/MediVoice")
            }
            val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: throw IllegalStateException("MediaStore")
            contentResolver.openOutputStream(uri).use { it!!.write(bytes) }
            "Đã lưu $name vào Tải xuống › MediVoice."
        } catch (e: Exception) {
            "Không lưu được tệp: ${e.message}"
        }
        runOnUiThread { Toast.makeText(this, message, Toast.LENGTH_LONG).show() }
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION") super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_FILE) return
        val cb = fileCallback ?: return
        fileCallback = null
        cb.onReceiveValue(WebChromeClient.FileChooserParams.parseResult(resultCode, data))
    }

    @Deprecated("Deprecated in Java")
    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        @Suppress("DEPRECATION") super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_BLE) {
            bleAnswer?.countDown()
            bleAnswer = null
            return
        }
        if (requestCode != REQ_CAMERA) return
        val r = pendingCamera ?: return
        pendingCamera = null
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            r.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE))
        } else {
            r.deny()
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() {
        val w = web
        if (w != null && w.canGoBack()) w.goBack() else @Suppress("DEPRECATION") super.onBackPressed()
    }

    override fun onDestroy() {
        web?.destroy()
        web = null
        super.onDestroy()
    }
}
