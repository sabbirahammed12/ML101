package com.myproject.phonecam

import java.io.IOException

/** One server for the whole app, so it keeps running when the screen is recreated. */
object StreamServer {

    const val PORT = 8080
    val hub = FrameHub()
    private var server: MjpegServer? = null

    /** How many viewers (PC, browser) are connected right now. */
    val viewers: Int get() = server?.viewerCount ?: 0

    /** Starts the server if it is not running. Returns an error message, or null when all is well. */
    @Synchronized
    fun start(): String? {
        if (server?.isRunning == true) return null
        return try {
            val s = MjpegServer(
                PORT, hub,
                statusJson = SessionControl::statusJson,
                onCommand = SessionControl::command,
                onMessage = SessionControl::setPcMessage,
            )
            s.start()
            server = s
            null
        } catch (e: IOException) {
            "Port $PORT is busy (${e.message}). Close other camera apps such as IP Webcam, then open this app again."
        }
    }

    @Synchronized
    fun stop() {
        server?.stop()
        server = null
    }
}
