package com.myproject.phonecam

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * Camera Detector: shows the camera and sends every picture as a JPEG to [StreamServer], which streams it to the PC.
 * The Start / Pause / Cut buttons control the session on the PC (Notebook 4). The screen stays on while the app is
 * open; closing the app stops the stream.
 */
class MainActivity : ComponentActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var sessionText: TextView
    private lateinit var pcText: TextView
    private lateinit var addressText: TextView
    private lateinit var statusText: TextView
    private lateinit var startButton: Button
    private lateinit var pauseButton: Button
    private lateinit var cutButton: Button
    private lateinit var resolutionButton: Button
    private lateinit var qualityButton: Button
    private lateinit var fpsButton: Button
    private lateinit var cameraButton: Button
    private lateinit var settings: Settings

    private val cameraThread: ExecutorService = Executors.newSingleThreadExecutor()
    private val ui = Handler(Looper.getMainLooper())
    private var serverError: String? = null

    // written by the camera thread, shown on screen once per second
    private val picturesSent = AtomicInteger(0)
    @Volatile private var lastJpegBytes = 0
    @Volatile private var lastPictureSize = ""

    private val askCameraPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                startCamera()
            } else {
                statusText.text = "The camera permission is needed. Allow it in Settings > Apps > Phone Webcam > Permissions."
            }
        }

    private val refreshEverySecond = object : Runnable {
        override fun run() {
            refreshInfo()
            ui.postDelayed(this, 1000)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        previewView = findViewById(R.id.preview)
        sessionText = findViewById(R.id.session)
        pcText = findViewById(R.id.pc_message)
        addressText = findViewById(R.id.addresses)
        statusText = findViewById(R.id.status)
        startButton = findViewById(R.id.btn_start)
        pauseButton = findViewById(R.id.btn_pause)
        cutButton = findViewById(R.id.btn_cut)
        resolutionButton = findViewById(R.id.btn_resolution)
        qualityButton = findViewById(R.id.btn_quality)
        fpsButton = findViewById(R.id.btn_fps)
        cameraButton = findViewById(R.id.btn_camera)
        settings = Settings(getSharedPreferences("settings", MODE_PRIVATE))
        hideSystemBars()

        startButton.setOnClickListener {
            it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            SessionControl.start()
            refreshInfo()
        }
        pauseButton.setOnClickListener {
            it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            SessionControl.pause()
            refreshInfo()
        }
        cutButton.setOnClickListener {
            it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            SessionControl.cut()
            refreshInfo()
        }
        resolutionButton.setOnClickListener {
            settings.resolution = (settings.resolution + 1) % RESOLUTIONS.size
            showSettings()
            restartCamera()
        }
        qualityButton.setOnClickListener {
            settings.quality = (settings.quality + 1) % QUALITIES.size
            showSettings()
        }
        fpsButton.setOnClickListener {
            settings.fps = (settings.fps + 1) % FPS_LIMITS.size
            showSettings()
        }
        cameraButton.setOnClickListener {
            settings.frontCamera = !settings.frontCamera
            showSettings()
            restartCamera()
        }
        showSettings()

        serverError = StreamServer.start()
        if (hasCameraPermission()) startCamera() else askCameraPermission.launch(Manifest.permission.CAMERA)
    }

    override fun onResume() {
        super.onResume()
        ui.post(refreshEverySecond)
    }

    override fun onPause() {
        ui.removeCallbacks(refreshEverySecond)
        super.onPause()
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraThread.shutdown()
        if (isFinishing) StreamServer.stop()
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun restartCamera() {
        if (hasCameraPermission()) startCamera()
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = try {
                future.get()
            } catch (e: Exception) {
                statusText.text = "Camera error: ${e.message}"
                return@addListener
            }
            val size = RESOLUTIONS[settings.resolution]
            val ratio = if (size.width * 3 == size.height * 4) {
                AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
            } else {
                AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY
            }
            val preview = Preview.Builder()
                .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio).build())
                .build()
            preview.setSurfaceProvider(previewView.surfaceProvider)

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setAspectRatioStrategy(ratio)
                        .setResolutionStrategy(
                            ResolutionStrategy(size, ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
                        )
                        .build()
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)   // never queue old pictures
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setOutputImageRotationEnabled(true)                                // pictures come out upright
                .build()
            analysis.setAnalyzer(cameraThread, JpegEncoder())

            val camera = if (settings.frontCamera) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, camera, preview, analysis)
            } catch (e: Exception) {
                statusText.text = "Camera error: ${e.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun showSettings() {
        resolutionButton.text = RESOLUTION_NAMES[settings.resolution]
        qualityButton.text = "Quality ${QUALITIES[settings.quality]}"
        fpsButton.text = "${FPS_LIMITS[settings.fps]} fps"
        cameraButton.text = if (settings.frontCamera) "Front camera" else "Back camera"
    }

    private fun refreshInfo() {
        showSession()
        val port = StreamServer.PORT
        val lines = StringBuilder()
        val addresses = Addresses.list()
        if (addresses.isEmpty()) lines.append("No Wi-Fi: connect the phone to Wi-Fi, or use a USB cable\n")
        for (a in addresses) lines.append("${a.label}:  http://${a.ip}:$port/video\n")
        lines.append("USB cable:  http://127.0.0.1:$port/video\n(after: adb forward tcp:$port tcp:$port)")
        addressText.text = lines.toString()

        val sent = picturesSent.getAndSet(0)
        val viewers = StreamServer.viewers
        statusText.text = serverError ?: if (viewers == 0) {
            "Waiting for the PC to connect...   $lastPictureSize"
        } else {
            "PC connected ($viewers)   sending $sent pictures/s   ${lastJpegBytes / 1024} KB each   $lastPictureSize"
        }
    }

    /** The session line, the PC's message and which buttons can be pressed. */
    private fun showSession() {
        val state = SessionControl.state
        val seconds = SessionControl.runningMs() / 1000
        val clock = "%02d:%02d".format(seconds / 60, seconds % 60)
        when (state) {
            SessionControl.State.READY -> {
                sessionText.text = "Ready: press Start"
                sessionText.setTextColor(0xFFFFFFFF.toInt())
            }
            SessionControl.State.RUNNING -> {
                sessionText.text = "\u25CF Recording  $clock"
                sessionText.setTextColor(0xFFFF5252.toInt())
            }
            SessionControl.State.PAUSED -> {
                sessionText.text = "Paused  $clock"
                sessionText.setTextColor(0xFFFFC107.toInt())
            }
        }
        startButton.text = if (state == SessionControl.State.PAUSED) "Resume" else "Start"
        setUsable(startButton, state != SessionControl.State.RUNNING)
        setUsable(pauseButton, state == SessionControl.State.RUNNING)
        setUsable(cutButton, state != SessionControl.State.READY)
        setUsable(resolutionButton, state == SessionControl.State.READY)     // picture size and camera: between sessions
        setUsable(cameraButton, state == SessionControl.State.READY)

        val messageAgeMs = System.currentTimeMillis() - SessionControl.pcMessageAtMs
        pcText.text = when {
            StreamServer.viewers == 0 -> "PC: not connected"
            SessionControl.pcMessage.isNotEmpty() && messageAgeMs < 10 * 60_000 -> "PC: ${SessionControl.pcMessage}"
            else -> "PC: connected"
        }
    }

    private fun setUsable(button: Button, usable: Boolean) {
        button.isEnabled = usable
        button.alpha = if (usable) 1f else 0.35f
    }

    private fun hideSystemBars() {
        val controller = WindowCompat.getInsetsController(window, window.decorView)
        controller.hide(WindowInsetsCompat.Type.systemBars())
        controller.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        val overlay = findViewById<View>(R.id.overlay)
        val pad = (12 * resources.displayMetrics.density).toInt()
        ViewCompat.setOnApplyWindowInsetsListener(overlay) { view, insets ->
            // keep the text and buttons away from the camera notch and rounded corners
            val cut = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            view.setPadding(pad + cut.left, pad + cut.top, pad + cut.right, pad + cut.bottom)
            insets
        }
    }

    /** Runs on the camera thread for every picture: makes a JPEG and hands it to the server. */
    private inner class JpegEncoder : ImageAnalysis.Analyzer {

        private val jpegBuffer = ByteArrayOutputStream(256 * 1024)
        private var bitmap: Bitmap? = null
        private var nextAt = 0.0
        private var wasWatching = false

        override fun analyze(image: ImageProxy) {
            try {
                val watching = StreamServer.viewers > 0
                if (watching != wasWatching) {           // the PC just connected or left: react at once
                    wasWatching = watching
                    nextAt = 0.0
                }
                // full speed while someone watches; 1 picture per second otherwise (saves battery)
                val gapMs = if (watching) 1000.0 / FPS_LIMITS[settings.fps] else 1000.0
                val now = SystemClock.elapsedRealtime().toDouble()
                if (now + 3 < nextAt) return
                nextAt = if (now - nextAt > gapMs) now + gapMs else nextAt + gapMs

                val picture = toBitmap(image)
                jpegBuffer.reset()
                picture.compress(Bitmap.CompressFormat.JPEG, QUALITIES[settings.quality], jpegBuffer)
                val jpeg = jpegBuffer.toByteArray()
                StreamServer.hub.publish(jpeg)
                picturesSent.incrementAndGet()
                lastJpegBytes = jpeg.size
                lastPictureSize = "${image.width} x ${image.height}"
            } catch (e: Exception) {
                Log.w(TAG, "Could not send a picture", e)
            } finally {
                image.close()
            }
        }

        private fun toBitmap(image: ImageProxy): Bitmap {
            val plane = image.planes[0]
            val w = image.width
            val h = image.height
            if (plane.pixelStride == 4 && plane.rowStride == w * 4) {
                // no padding between rows: copy straight into one reused bitmap (fast, no garbage)
                var b = bitmap
                if (b == null || b.width != w || b.height != h) {
                    b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                    bitmap = b
                }
                val pixels = plane.buffer
                pixels.rewind()
                b.copyPixelsFromBuffer(pixels)
                return b
            }
            return image.toBitmap()                     // padded rows: let CameraX convert
        }
    }

    companion object {
        private const val TAG = "PhoneWebcam"
    }
}
