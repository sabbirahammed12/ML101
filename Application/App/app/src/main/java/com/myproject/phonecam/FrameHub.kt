package com.myproject.phonecam

import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock

/**
 * Holds only the newest JPEG picture.
 *
 * Every viewer asks for "a picture newer than the one I sent last". A viewer on a slow connection therefore
 * skips pictures instead of falling behind, which keeps the delay low.
 */
class FrameHub {

    class Frame(val seq: Long, val timeMs: Long, val jpeg: ByteArray)

    private val lock = ReentrantLock()
    private val newFrame = lock.newCondition()
    private var current: Frame? = null

    /** Called by the camera for every encoded picture. */
    fun publish(jpeg: ByteArray, timeMs: Long = System.currentTimeMillis()) {
        lock.lock()
        try {
            current = Frame((current?.seq ?: 0L) + 1, timeMs, jpeg)
            newFrame.signalAll()
        } finally {
            lock.unlock()
        }
    }

    /** The newest picture, or null before the camera has sent one. */
    fun latest(): Frame? {
        lock.lock()
        try {
            return current
        } finally {
            lock.unlock()
        }
    }

    /** The newest picture if it is newer than [lastSeq]. Waits up to [timeoutMs] for one; null on timeout. */
    fun awaitNewer(lastSeq: Long, timeoutMs: Long): Frame? {
        lock.lock()
        try {
            var nanos = TimeUnit.MILLISECONDS.toNanos(timeoutMs)
            while (true) {
                val frame = current
                if (frame != null && frame.seq != lastSeq) return frame
                if (nanos <= 0L) return null
                nanos = newFrame.awaitNanos(nanos)
            }
        } finally {
            lock.unlock()
        }
    }
}
