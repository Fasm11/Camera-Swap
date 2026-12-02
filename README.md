# Face Swap Filter

Live camera in, your face swapped for a Target Face, shown in a clean **Output window** that you share in Discord. No camera driver and no OBS needed.
Personal use only: the insightface pretrained models are non-commercial. Only use faces of people who agreed.

## Install (Windows 10/11)

1. Install [Python 3.12](https://www.python.org/downloads/). Tick "Add python.exe to PATH".
2. Put `inswapper_128.onnx` (sent to you separately) into the `models` folder.
3. Double-click `install.bat`. It sets everything up (a few GB, a few minutes). An NVIDIA GPU is strongly recommended; without one it runs on CPU at a few fps.

Optional: install [OBS Studio](https://obsproject.com/) if you want the swap to show up as a real camera named "OBS Virtual Camera" in Discord. The app feeds it automatically when OBS is installed (open OBS once, click Start Virtual Camera then Stop, close OBS, so its driver is registered). Without OBS, everything else works.

## Something broke?

Click **Copy debug info** on the Main tab and paste the result in a message. It has your Python, GPU, settings and last error. It leaves out the face folder name and your Windows user name.

## Update

Click **Update now** in the app's Main tab (stop the swap first). It downloads the latest version from GitHub, replaces only the code and docs, installs any new packages, and restarts itself. Your `models`, `faces` and `settings.json` are never touched. Nothing is run from a downloaded script, so Windows has nothing to warn about.

`update.bat` still works as a backup, but Windows may warn about it (see below).

### Windows says it is dangerous ("Windows protected your PC")

That is SmartScreen. It warns about any `.bat` or `.ps1` that came from the internet and is not signed with a paid certificate. The files are plain text you can open in Notepad to read. To get past it:

- Best: before unzipping, right-click the zip, choose **Properties**, tick **Unblock**, click OK, then unzip. Nothing will warn.
- Or: on the warning, click **More info**, then **Run anyway**.
- After the first install, use **Update now** in the app instead of `update.bat`.

If instead Windows Security (Defender) says it removed or blocked a threat, tell me the exact name it shows.

## Use

1. Click **Faces...** on the Main tab, make a **New face**, and add 1 to 10 photos of one person (front, plus sides if you have them), or take them with the camera. (Or make a folder `faces\<name>\` by hand.) Each photo needs exactly one face the app can find. Blurry photos are accepted (you get a note), but sharper ones give a better likeness.
2. Double-click `run.bat`. Pick the camera and face, click Start. Confirm consent once per folder. The first Start downloads more models. After that, the app starts by itself on launch with your last face (turn off with **Start on launch**).
3. In Discord, join a call and click **Share Your Screen**, then choose the window **"Face Swap Output"**. Friends see the swap. (Or, with OBS installed: Settings, Voice & Video, Camera: "OBS Virtual Camera".)
4. **F9** swap on/off (off sends black). **F10** Raw Feed on/off. **F11** switches to the next face while running (only faces you have already started once, so consent is given). The same buttons are in the window. The camera list shows device names; OBS Virtual Camera is hidden so you cannot pick your own output.
5. The window shows the version. On start it asks GitHub once if a newer `VERSION` exists and tells you to run `update.bat`. Turn that off with **Check GitHub for updates** in Settings.

The **Settings** tab (saved in `settings.json`): resolution, auto-lower resolution below 15 fps, how long to hold the last frame when the face is lost, what to send after that (`raw` = your real face, `black` = hide it), detection size (bigger finds turned faces better but is slower), start on launch, the Output window, optional OBS feed, mirror output, hotkeys, and the preview. Resolution and detection size apply on the next Start.

**Face enhancer (optional):** much sharper face, but it uses a lot of GPU and lowers fps. Put `GFPGANv1.4.onnx` into `models` (find it yourself, like `inswapper_128.onnx`; it is not bundled), restart the app, then tick **Face enhancer** in Settings. Use **Enhancer strength** to blend it in (0.6-0.9 looks natural). While it is on, plain sharpening is skipped. If it is ticked but the file is missing, the status line says so.

**Track the face** (on by default): after it finds your face, the app searches near that spot, so the detector sees your face bigger. Landmarks are more exact, side turns hold better, and it is a little faster. It does a full-frame look every 30 frames, so a new or bigger face is still noticed.

**Presets:** set sharpening, colour match, stabilize and the enhancer the way you like for one face, then click **Save look as preset for this face** in Settings. Picking that face later (or F11) loads its look by itself. **Remove preset** undoes it.

**Tray icon:** the app puts an icon in the system tray (right-click: Show window, Swap on/off, Raw Feed, Next face, Quit). The window's X hides it to the tray so the swap keeps running during a call; turn that off with **Close button hides to tray**. **Start hidden in the tray** launches it without a window (with Start on launch it connects by itself).

**Settings** now has four pages: Picture, Stability, App, and Tools. **Theme** is dark by default (switch to light, and turn on **Larger text**, on the App page; it changes live when you save).

**Faces screen** (Main tab, **Faces...**): see every face with a thumbnail, how many photos it has, and whether consent was given. **New face**, **Add photos** (pick files; they are copied in, up to 10, nothing is overwritten), **Take photo** (a live camera preview and a button; stop the swap first), **Rename** (its preset and consent follow the new name), **Delete** (asks first, permanent), **Use this face**. No more making folders by hand.

**Tools page:**
- **Auto-tune for this PC** times the swap model, detection and the per-frame work at each resolution (about 10 seconds), explains the result, and applies it only if you say yes. It assumes a close-up face (45% of the picture height), so it is on the careful side.
- **Probe camera** finds out what the picked camera really delivers (for example 1080p only at 30 fps, 720p at 60). Afterwards, if your settings ask for something the camera cannot do, the app quietly uses the closest mode it can and says so in the status line. Stop the swap first.
- **System check** says what is ready and what is missing (GPU, models, camera, faces) with how to fix each. It also opens once on the very first start.

**Picture quality extras (Picture page):**
- The swapped face now blends through an oval that fades out at the forehead, so no square corners or hairline seams.
- **Camera grain on the face** adds the live camera's own noise level to the pasted face, so it does not look cleaner than the rest of you.
- Colour match now follows a real lighting change (lamp on) within a quarter second, but still ignores one odd frame.
- **Face enhancer** in Smooth mode runs behind (GFPGAN is slow) and its result is placed with fresh landmarks every frame; plain sharpening fills in until the first result. Still needs `GFPGANv1.4.onnx`.
- **Mugs, phones, hair stay in front (experimental, off by default):** learns your skin colour and keeps anything that is clearly a different colour in front of the swapped face. Limits: a hand is skin-coloured and is NOT detected; eyes, brows and lips are never touched; shadows or stubble can be flagged, which shows a patch of your real face. Turn it on only if you need it.

**Colour match** pulls the swapped face toward your live skin tone and lighting (default 0.7; 0 = off). Its colour numbers are averaged over time, so brightness does not pump. If the face looks washed out, lower it.

**Stabilize face** and **Stability** fight jitter. Face detection is a little noisy on every frame, and at 60 fps that noise would make the pasted face tremble. A filter smooths a steady face hard and lets fast head moves through almost untouched. **Stability** goes from 0 (light) to 1 (heavy); the default 0.7 cut test jitter by about 70% with only a few pixels of lag on a fast head turn. If the face still trembles, raise it to 0.85-0.95. If slow head movements feel floaty or behind, lower it to 0.4-0.5. Landmarks for tracking always come from a crop around the face (never mixed with full-frame ones), which also avoids a small jump every half second.

**Stable 24 fps (the default):** the picture is delivered at exactly even 24 fps spacing. Uneven timing looks like jitter even when the average fps is fine, so each frame waits for its slot. At 24 fps each frame has about 41 ms to work with, and the whole pipeline uses about 15 ms of it at 1080p, so there is room to spare. The status line shows `ms/frame` used out of the slot, and how many frames were late.

**Why the face used to tremble, and the fix:** the swap model and the face detector share the GPU, so under load the detector only answers 10-20 times a second, in uneven steps. Pasting the face straight from those answers looks like jitter. Now the face is followed **every frame with optical flow** (many small points on the face, fitted with one shift/rotation/zoom, on the CPU, about 4 ms). Detections only nudge it back so drift cannot build up, and the detector's landmarks are averaged over up to 3 slightly shifted looks (**Landmark samples**) before that. If you ever want the old behaviour, untick **Follow face every frame**. The **Stable 24 fps preset** button in Settings sets all of this in one click (needed if you used an older version: your saved settings keep the old values).

**1080p at 60 fps (Smooth mode, on by default):** the swap model needs about 45 ms per run on an RTX 2070, so on its own it cannot reach 60 fps. In Smooth mode the model runs in the background (about 20 times a second) and face detection runs in its own thread too. Every video frame is still the live camera frame, with the latest swapped face placed on it using fresh landmarks, so head movement stays at full frame rate. Mouth and expression changes update at the model's rate, so they can look a little behind the head. Settings: **Frame rate** (30 or 60) and **Smooth mode**; both Frame rate and Resolution apply on the next Start. Turn Smooth mode off to swap every frame (slower, but expressions are exact). The camera itself must offer 1080p60: if the status line shows less than 60 fps with low ms/frame, the camera or its USB port is the limit. Discord itself may cap what friends see (screen share and camera are usually 30 fps unless the sender has Nitro).

Picture quality: pick 1920x1080 if your camera and PC keep up (the app lowers it by itself below 15 fps). The swap model works at 128 px, so the face is softer than the rest; **Face sharpening** adds back some crispness (raise it for more, 0 turns it off; too high looks crunchy).

## Tests

```powershell
pip install pytest
python -m pytest test_app.py
```
