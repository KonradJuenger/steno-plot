# Steno Plot

Steno Plot turns a German or English conversation into cursive handwriting on A4 paper. It runs locally on Windows x64 and drives a GRBL pen plotter over USB. A built-in simulation lets you try it without a machine.

![Steno Plot writes a German sentence in pale grey, then retraces it in black](docs/handwriting.gif)

Words appear in grey as they join the queue. The app traces the same strokes in black as the plotter writes. **The physical pen writes each word once.** Listening continues while the pen catches up or you change the paper.

## Quick start

Use Windows x64, PowerShell and [uv](https://docs.astral.sh/uv/). The first run downloads Python 3.12 if needed, installs the locked dependencies and fetches about 1.6 GB of models and runtimes.

```powershell
git clone https://github.com/KonradJuenger/steno-plot.git
cd steno-plot
uv run --locked fetch_models.py
uv run --locked app.py
```

For later sessions, run `uv run --locked app.py`. Once setup is complete, speech recognition and handwriting work offline. If you have a packaged build, extract the full ZIP and open `StenoPlot/StenoPlot.exe`. Keep the `_internal` folder beside it.

### Try it without hardware

1. Choose **Connect → Simulation**, then **Set home → Simulate**.
2. Select **DE** or **EN**, click **Listen** and speak a few sentences. Pause for about a second to finish a phrase. **Stop listening** processes the last phrase.
3. To skip the microphone, press **Ctrl+T**, type a sentence and press **Enter**.
4. Choose **… → New session** before connecting a real plotter if you want to discard the simulated pages. Pause and stop listening first.

The page shows handwriting only. Move the pointer or press **Tab** to reveal the controls. **F11** toggles fullscreen. The controls fade after a moment of inactivity, along with the pointer in fullscreen.

## Plot on A4

Check **… → Settings** before connecting. The app assumes a portrait sheet with its origin at the **top right**, positive X moving **down** and positive Y moving **left**. Check travel and servo direction with the pen removed. The machine needs 297 mm of X travel and 210 mm of Y travel for the full page.

| Setting | Default |
| --- | --- |
| Serial connection | 115200 baud |
| Pen up / down | `M5` / `M3 S1000` |
| Servo delay | 200 ms |
| Write / travel | 120 / 120 mm/s |
| Lowercase height | 1.9 mm |

Saved settings take precedence. The default feed has only been tested in simulation. Start at a speed your machine can handle and check a short sample for missed steps and marks during travel.

1. Secure the paper and manually position the raised pen at the top right. Close any other serial controller.
2. Choose **Connect**, select the COM port and confirm **Set home**. This sets the current position as G54 work zero. There is no automatic homing cycle.
3. Press **Plot** to write queued and incoming words. **Pause** finishes the current word. Click the port name while paused and idle to disconnect.
4. At a page break, replace the sheet and reposition the raised pen. Choose **Next sheet**, then **Plot**.

**Esc stops active plotting even when the controls are hidden.** It requests a GRBL soft reset and disconnects. Keep the physical stop or power switch accessible in case USB fails. Check the pen and set home again before resuming. An interrupted word will be retraced.

The black animation estimates pen position from feed rates and lift times. The app waits for GRBL to report idle before advancing to the next word. A 102-word bilingual sample gave an estimated 41 words per minute at the defaults, excluding acceleration, USB delays and paper changes. Expect a backlog during normal conversation.

## Speech and handwriting

- **German** uses [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) on the CPU through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).
- **English** uses [Whisper Large V3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) through [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and [Whisper.net’s Vulkan runtime](https://github.com/sandrohanea/whisper.net). If Vulkan is unavailable, the app falls back to Parakeet.
- **Noisy rooms** use a lower speech threshold by default. Select a close microphone in **… → Settings**. Turn off **Pick up quieter voices** if background conversations dominate. [Silero VAD](https://github.com/snakers4/silero-vad) finds pauses. During continuous speech the app looks for shorter gaps after 12 seconds and splits near a quiet point by 20 seconds. Overlapping voices can still produce errors.
- **Cursive** uses single-line letter shapes with slight variations in slant and proportion. Curves connect adjacent lowercase letters. **Freehand** uses a [neural handwriting model](https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit) for more variation and can merge or miss letters. Choose the style and height before adding words. Toggle **… → Show baselines** at any time.

Audio stays in memory. Use **… → Save transcript** to keep a UTF-8 text copy before closing. Sessions are not restored automatically. Optional [speaker grouping](https://github.com/moonshine-ai/moonshine/blob/main/docs/diarization-models.md) starts fresh each time you listen. Assign names in **… → Transcript and speakers**. Names appear only in the transcript.

## Test and build

After downloading the models, run these checks from the project directory.

```powershell
uv run --locked python -m pytest -q
uv run --locked app.py --check
```

The offline check loads the speech and handwriting models and exercises Qt rendering without opening a microphone or serial port. To create a standalone Windows build, close any running copy of Steno Plot and run `./build.ps1` in PowerShell 7. The script runs the tests, builds and checks the executable, then creates `dist/StenoPlot-Windows-x64.zip`.

## License

Steno Plot’s source code is available under the [MIT License](LICENSE). Downloaded models, native runtimes and third-party libraries retain their own licenses. The repository includes notices for [Parakeet](parakeet-LICENSE.txt), [Silero](silero-LICENSE.txt), [Whisper](whisper-LICENSE.txt), [whisper.cpp](whisper.cpp-LICENSE.txt), [Whisper.net](whisper.net-LICENSE.txt) and [Freehand](handwriting-LICENSE.txt).

Before redistributing a packaged build, review the [Moonshine model terms](https://github.com/moonshine-ai/moonshine/blob/main/docs/license.md), [speaker model attribution](https://huggingface.co/pyannote/speaker-diarization-community-1) and the terms for the bundled models and libraries.
