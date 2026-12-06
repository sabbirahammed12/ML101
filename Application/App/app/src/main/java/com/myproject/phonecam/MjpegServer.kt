package com.myproject.phonecam

import java.io.BufferedOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URLDecoder
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * A tiny web server that sends the newest pictures of [hub] as an MJPEG stream, the same format as the
 * "IP Webcam" app, so OpenCV, Notebook 4 and web browsers can all read it.
 *
 *   /video      the live stream
 *   /shot.jpg   one picture
 *   /           a web page that shows the stream (to test from a browser)
 *   /status     the Start / Pause / Cut state, for the PC          (when [statusJson] is given)
 *   /control    ?do=start|pause|cut: the PC changes the state      (when [onCommand] is given)
 *   /pc         ?msg=...: a message from the PC, shown on the phone (when [onMessage] is given)
 */
class MjpegServer(
    val port: Int,
    private val hub: FrameHub,
    private val maxViewers: Int = 8,
    private val statusJson: (() -> String)? = null,
    private val onCommand: ((String) -> Boolean)? = null,
    private val onMessage: ((String) -> Unit)? = null,
) {

    private val viewers = AtomicInteger(0)
    private val sockets = ConcurrentHashMap.newKeySet<Socket>()
    @Volatile private var running = false
    private var serverSocket: ServerSocket? = null
    private var pool: ExecutorService? = null

    /** How many streams are open right now (the PC, a browser, ...). */
    val viewerCount: Int get() = viewers.get()
    val isRunning: Boolean get() = running

    @Throws(IOException::class)
    fun start() {
        if (running) return
        val ss = ServerSocket()
        ss.reuseAddress = true
        ss.bind(InetSocketAddress(port))     // every network: Wi-Fi, hotspot, USB tethering and "adb forward"
        val threads = Executors.newCachedThreadPool { task -> Thread(task, "mjpeg-viewer").apply { isDaemon = true } }
        serverSocket = ss
        pool = threads
        running = true
        Thread({ acceptLoop(ss, threads) }, "mjpeg-accept").apply { isDaemon = true }.start()
    }

    fun stop() {
        running = false
        try {
            serverSocket?.close()
        } catch (e: IOException) {
        }
        for (s in sockets) closeQuietly(s)
        pool?.shutdownNow()
        serverSocket = null
        pool = null
    }

    private fun acceptLoop(ss: ServerSocket, threads: ExecutorService) {
        while (running) {
            val socket = try {
                ss.accept()
            } catch (e: IOException) {
                break                            // the server was stopped
            }
            sockets.add(socket)
            try {
                threads.execute { serve(socket) }
            } catch (e: Exception) {
                sockets.remove(socket)
                closeQuietly(socket)
            }
        }
    }

    private fun serve(socket: Socket) {
        try {
            socket.tcpNoDelay = true
            socket.soTimeout = 10_000
            val input = socket.getInputStream().buffered()
            val requestLine = readLine(input) ?: return
            var host = ""
            while (true) {                       // the request headers end with an empty line
                val line = readLine(input) ?: return
                if (line.isEmpty()) break
                if (line.startsWith("Host:", ignoreCase = true)) host = line.substring(5).trim()
            }
            val parts = requestLine.split(" ")
            val method = parts.getOrElse(0) { "" }
            val target = parts.getOrElse(1) { "/" }
            val path = target.substringBefore('?')
            val query = parseQuery(target.substringAfter('?', ""))
            val out = BufferedOutputStream(socket.getOutputStream(), 32 * 1024)
            val status = statusJson
            val command = onCommand
            val message = onMessage
            when {
                method != "GET" -> sendText(out, 405, "Method Not Allowed", "Only GET is supported")
                path == "/video" || path == "/videofeed" || path == "/mjpeg" -> sendStream(socket, out)
                path == "/shot.jpg" || path == "/photo.jpg" -> sendShot(out)
                path == "/" || path == "/index.html" -> sendPage(out, host)
                path == "/status" && status != null -> sendJson(out, 200, status())
                path == "/control" && command != null && status != null ->
                    if (command(query["do"] ?: "")) sendJson(out, 200, status())
                    else sendJson(out, 400, "{\"error\":\"use /control?do=start, pause or cut\"}")
                path == "/pc" && message != null -> {
                    message(query["msg"] ?: "")
                    sendText(out, 200, "OK", "ok")
                }
                else -> sendText(out, 404, "Not Found", "Open /video for the live stream")
            }
        } catch (e: IOException) {
            // the viewer went away
        } catch (e: InterruptedException) {
            // the server is stopping
        } finally {
            sockets.remove(socket)
            closeQuietly(socket)
        }
    }

    private fun sendStream(socket: Socket, out: OutputStream) {
        if (viewers.incrementAndGet() > maxViewers) {
            viewers.decrementAndGet()
            sendText(out, 503, "Service Unavailable", "Too many viewers")
            return
        }
        try {
            // A small send buffer: when the network is slower than the camera, the next write waits a little and
            // then sends the NEWEST picture. Old pictures are skipped instead of piling up (that pile-up is lag).
            socket.sendBufferSize = SEND_BUFFER_BYTES
            socket.soTimeout = 0
            out.write(ascii("HTTP/1.1 200 OK\r\n" +
                    "Content-Type: multipart/x-mixed-replace; boundary=$BOUNDARY\r\n" +
                    "Cache-Control: no-cache, no-store, must-revalidate\r\n" +
                    "Pragma: no-cache\r\n" +
                    "Connection: close\r\n\r\n"))
            out.flush()
            var lastSeq = -1L
            while (running) {
                val frame = hub.awaitNewer(lastSeq, 1000) ?: continue
                lastSeq = frame.seq
                out.write(ascii("--$BOUNDARY\r\n" +
                        "Content-Type: image/jpeg\r\n" +
                        "Content-Length: ${frame.jpeg.size}\r\n" +
                        "X-Timestamp: ${frame.timeMs}\r\n\r\n"))
                out.write(frame.jpeg)
                out.write(CRLF)
                out.flush()
            }
        } finally {
            viewers.decrementAndGet()
        }
    }

    private fun sendShot(out: OutputStream) {
        val frame = hub.latest() ?: hub.awaitNewer(-1L, 3000)
        if (frame == null) {
            sendText(out, 503, "Service Unavailable", "No picture yet: is the camera running?")
            return
        }
        out.write(ascii("HTTP/1.1 200 OK\r\n" +
                "Content-Type: image/jpeg\r\n" +
                "Content-Length: ${frame.jpeg.size}\r\n" +
                "Cache-Control: no-cache\r\n" +
                "Connection: close\r\n\r\n"))
        out.write(frame.jpeg)
        out.flush()
    }

    private fun sendPage(out: OutputStream, host: String) {
        val address = if (host.isNotEmpty()) "http://${escapeHtml(host)}/video" else "/video"
        val html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Camera Detector</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}
img{max-width:100%;max-height:85vh;display:block;margin:0 auto}code{background:#333;padding:2px 6px;border-radius:4px}</style>
</head><body><img src="/video" alt="live camera">
<p>Notebook 4 setting: <code>CAMERA_SOURCE = "$address"</code></p></body></html>
"""
        val body = html.toByteArray(Charsets.UTF_8)
        out.write(ascii("HTTP/1.1 200 OK\r\n" +
                "Content-Type: text/html; charset=utf-8\r\n" +
                "Content-Length: ${body.size}\r\n" +
                "Connection: close\r\n\r\n"))
        out.write(body)
        out.flush()
    }

    private fun sendJson(out: OutputStream, code: Int, json: String) {
        val body = json.toByteArray(Charsets.UTF_8)
        out.write(ascii("HTTP/1.1 $code ${if (code == 200) "OK" else "Bad Request"}\r\n" +
                "Content-Type: application/json\r\n" +
                "Content-Length: ${body.size}\r\n" +
                "Cache-Control: no-cache\r\n" +
                "Connection: close\r\n\r\n"))
        out.write(body)
        out.flush()
    }

    private fun sendText(out: OutputStream, code: Int, reason: String, text: String) {
        val body = (text + "\n").toByteArray(Charsets.UTF_8)
        out.write(ascii("HTTP/1.1 $code $reason\r\n" +
                "Content-Type: text/plain; charset=utf-8\r\n" +
                "Content-Length: ${body.size}\r\n" +
                "Connection: close\r\n\r\n"))
        out.write(body)
        out.flush()
    }

    /** One line of the request without CR LF, or null at the end of the stream. */
    private fun readLine(input: InputStream): String? {
        val sb = StringBuilder()
        while (true) {
            val b = input.read()
            if (b < 0) return if (sb.isEmpty()) null else sb.toString()
            if (b == '\n'.code) return sb.toString().trimEnd('\r')
            if (sb.length < 8192) sb.append(b.toChar())
        }
    }

    private fun closeQuietly(socket: Socket) {
        try {
            socket.close()
        } catch (e: IOException) {
        }
    }

    companion object {
        const val BOUNDARY = "phonecamframe"
        const val SEND_BUFFER_BYTES = 64 * 1024
        private val CRLF = byteArrayOf(13, 10)

        private fun ascii(text: String): ByteArray = text.toByteArray(Charsets.US_ASCII)

        /** "do=cut&x=1" -> {do=cut, x=1}, with %-codes decoded */
        private fun parseQuery(query: String): Map<String, String> =
            query.split('&').filter { it.isNotEmpty() }.associate { part ->
                decode(part.substringBefore('=')) to decode(part.substringAfter('=', ""))
            }

        private fun decode(text: String): String = try {
            URLDecoder.decode(text, "UTF-8")
        } catch (e: Exception) {
            text
        }

        private fun escapeHtml(text: String): String =
            text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;")
    }
}
