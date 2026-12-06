# Camera Detector

Your own Android app that turns the phone into the camera for your PC's tracker (Notebook 4). The phone sends its picture as a live video stream. Its **Start**, **Pause** and **Cut** buttons control the tracking sessions on the PC, so you don't need to touch the PC while recording.

```
phone (Camera Detector) ── USB cable or Wi-Fi ──► PC: Notebook 4
   Start / Pause / Cut  ─────────────────────────►  records, tracks, makes the result
   "PC: making the result ..." ◄──────────────────  messages back to the phone
```

You need:
- Android Studio (the latest version)
- an Android phone with Android 7.0 or newer
- a USB cable

---

## 1. Put the app on your phone

1. Unzip `CameraDetector.zip`. In Android Studio, choose **File > Open** and select the `CameraDetector` folder (the one that contains `app` and `settings.gradle.kts`). Wait for **Gradle sync** to finish.
2. The phone needs **USB debugging** turned on. You already did this if you installed Phone Webcam; otherwise:
   - Go to **Settings > About phone** and tap **Build number** 7 times.
   - Go to **Developer options** and turn on **USB debugging**.
3. Connect the cable, pick your phone at the top of Android Studio, and click **Run ▶**.
4. Allow the camera when the app asks.

This **replaces** the old "Phone Webcam" app on the phone. It's the same app with a new name, icon and buttons, and your picture settings are kept. You can delete the old `PhoneWebcam` folder on the PC.

## 2. Connect the PC

### USB cable (recommended: no Wi-Fi lag)
Run this in PowerShell once after plugging in:
```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" forward tcp:8080 tcp:8080
```
In Notebook 4, use:
```python
CAMERA_SOURCE = "http://127.0.0.1:8080/video"
```
Run the `adb forward` line again whenever you replug the cable.

### Wi-Fi
Connect the phone and the PC to the same Wi-Fi, then use the Wi-Fi address the app shows, e.g. `CAMERA_SOURCE = "http://192.168.0.105:8080/video"`.

To test the connection, open the address without `/video` in Chrome on the PC (`http://127.0.0.1:8080/` for USB). You should see the live picture.

## 3. Record with the phone buttons

| Button | What happens on the PC |
|---|---|
| **Start** (green) | a new session begins: the PC records the camera and tracks live |
| **Pause** (yellow) | the recording holds; the paused time is left out of the video |
| **Resume** (green, while paused) | the recording goes on |
| **Cut** (red) | the session ends; the PC makes the result (tracked video + movement table, like Notebook 3), then waits for the next Start |

The top-left corner of the phone shows:
- **Ready: press Start**, **● Recording 00:42** or **Paused 00:42**: the session and its recording time
- **PC: …**: what the PC is doing, e.g. `PC: making the result ...`, then `PC: result saved: 3 object(s). Start = new session`
- the addresses to use for USB and Wi-Fi

Wait for **PC: result saved** before pressing Start again. A Start pressed earlier only begins recording once the PC is ready.

The small buttons at the bottom change the picture: size (480p / 720p / 1080p), quality (50 / 70 / 90), speed (15 / 24 / 30 fps) and back / front camera. Picture size and camera can only be changed between sessions.

To quit on the PC, press **Q** in Notebook 4's live window. The phone then shows "PC: stopped".

## 4. Why the lag stays low

The app always sends the **newest** picture. If the network is slower than the camera, older pictures are skipped instead of piling up; that pile-up is what you see as lag. On a connection 3 times slower than the stream needs, the delay stayed at about 0.3 seconds. The USB cable skips Wi-Fi completely.

## 5. If something goes wrong

| Problem | Fix |
|---|---|
| "Port 8080 is busy" on the phone | Close IP Webcam or any other camera-server app, then open Camera Detector again |
| Black picture | Another app is using the camera: close it |
| "PC: not connected" | Check the `adb forward` line (USB) or the address (Wi-Fi), then run Notebook 4's Section 2 again |
| The buttons do nothing on the PC | Notebook 4 must print "Phone buttons: on" in Section 2, and `USE_PHONE_BUTTONS = True` must be set |
| Gradle sync says the plugin version is not supported | Update Android Studio |
| `adb.exe` not found | In Android Studio, go to **Tools > SDK Manager > SDK Tools** and install **Android SDK Platform-Tools** |

## 6. Privacy

While the app is open, anyone on the same Wi-Fi who knows the address can watch the camera and use its buttons. Use it on your own network, and press Back to close the app when you're done.

## 7. How the code is organized

`app/src/main/java/com/myproject/phonecam/`:

| File | What it does |
|---|---|
| `MainActivity.kt` | the screen, the camera (CameraX), the buttons; turns each picture into a JPEG |
| `SessionControl.kt` | the Start / Pause / Cut state that the PC follows |
| `MjpegServer.kt` | the small web server: `/video` (live stream), `/shot.jpg`, `/` (test page), `/status`, `/control`, `/pc` |
| `FrameHub.kt` | keeps only the newest picture, so slow viewers skip old ones |
| `StreamServer.kt` | one server for the whole app, on port 8080 |
| `Addresses.kt` | finds the phone's Wi-Fi, hotspot and USB addresses |
| `Settings.kt` | the picture choices |

The icon is in `res/drawable/ic_launcher_*.xml` (adaptive icon with a one-colour version for themed icons) and `res/mipmap/ic_launcher.xml` (for Android 7).

**What was tested:** the streaming and button code (`MjpegServer`, `SessionControl`, `FrameHub`, `Addresses`, `StreamServer`) was compiled and run on a PC, with Notebook 4 following Start, Pause, Resume and Cut from it. The screen code was checked for errors but could not be built there, because Google's Android downloads were blocked. Android Studio builds it on your PC.
