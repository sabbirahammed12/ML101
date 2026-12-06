package com.myproject.phonecam

import android.content.SharedPreferences
import android.util.Size

// The choices behind the four buttons
val RESOLUTIONS = listOf(Size(640, 480), Size(1280, 720), Size(1920, 1080))
val RESOLUTION_NAMES = listOf("480p", "720p", "1080p")
val QUALITIES = listOf(50, 70, 90)          // JPEG quality: lower = smaller pictures = less Wi-Fi lag
val FPS_LIMITS = listOf(15, 24, 30)

/** What the buttons are set to, remembered between app starts (stored as positions in the lists above). */
class Settings(private val prefs: SharedPreferences) {

    @Volatile
    var resolution = prefs.getInt("resolution", 1).coerceIn(0, RESOLUTIONS.lastIndex)     // 720p
        set(value) {
            field = value
            prefs.edit().putInt("resolution", value).apply()
        }

    @Volatile
    var quality = prefs.getInt("quality", 1).coerceIn(0, QUALITIES.lastIndex)              // 70
        set(value) {
            field = value
            prefs.edit().putInt("quality", value).apply()
        }

    @Volatile
    var fps = prefs.getInt("fps", 2).coerceIn(0, FPS_LIMITS.lastIndex)                     // 30
        set(value) {
            field = value
            prefs.edit().putInt("fps", value).apply()
        }

    @Volatile
    var frontCamera = prefs.getBoolean("front", false)
        set(value) {
            field = value
            prefs.edit().putBoolean("front", value).apply()
        }
}
