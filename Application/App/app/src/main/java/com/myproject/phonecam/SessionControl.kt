package com.myproject.phonecam

/**
 * The Start / Pause / Cut buttons on the phone.
 *
 * The PC (Notebook 4) reads the state at /status a few times per second and follows it:
 *   Start = begin recording and tracking (Resume after a pause)
 *   Pause = hold the recording
 *   Cut   = end the session; the PC then makes the result and waits for the next Start
 * The PC can send a short message to show on the phone (/pc?msg=...) and can end a session itself
 * (/control?do=cut), for example when Q is pressed on the PC.
 */
object SessionControl {

    enum class State { READY, RUNNING, PAUSED }

    @Volatile
    var state = State.READY
        private set

    /** Goes up with every new Start, so the PC can tell one session from the next. */
    @Volatile
    var session = 0
        private set

    /** The last message from the PC, shown on the phone. */
    @Volatile
    var pcMessage = ""
        private set

    @Volatile
    var pcMessageAtMs = 0L
        private set

    private var runStartedNs = 0L
    private var runBeforeNs = 0L          // recording time before the last pause

    @Synchronized
    fun start() {
        when (state) {
            State.READY -> {
                session++
                runBeforeNs = 0L
                runStartedNs = System.nanoTime()
                state = State.RUNNING
            }
            State.PAUSED -> {
                runStartedNs = System.nanoTime()
                state = State.RUNNING
            }
            State.RUNNING -> {}
        }
    }

    @Synchronized
    fun pause() {
        if (state == State.RUNNING) {
            runBeforeNs += System.nanoTime() - runStartedNs
            state = State.PAUSED
        }
    }

    @Synchronized
    fun cut() {
        if (state == State.RUNNING) runBeforeNs += System.nanoTime() - runStartedNs
        state = State.READY
    }

    /** Recording time of the current (or last) session, without the pauses. */
    @Synchronized
    fun runningMs(): Long {
        val now = if (state == State.RUNNING) System.nanoTime() - runStartedNs else 0L
        return (runBeforeNs + now) / 1_000_000
    }

    /** What the PC reads at /status. */
    fun statusJson(): String =
        "{\"state\":\"${state.name.lowercase()}\",\"session\":$session,\"running_ms\":${runningMs()}}"

    /** Commands from the PC: /control?do=start | pause | cut. Returns false for an unknown command. */
    fun command(what: String): Boolean = when (what) {
        "start" -> {
            start()
            true
        }
        "pause" -> {
            pause()
            true
        }
        "cut" -> {
            cut()
            true
        }
        else -> false
    }

    fun setPcMessage(text: String) {
        pcMessage = text.take(200)
        pcMessageAtMs = System.currentTimeMillis()
    }
}
