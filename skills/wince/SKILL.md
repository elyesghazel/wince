---
name: wince
description: Check a finished audio or video file by ear. Use after rendering or mixing a video, voiceover, promo or podcast, before saying it is done, since you cannot hear it yourself.
---

# wince

Run it on the final export, not on stems:

```sh
wince --json out.mp4        # or without installing: uvx wince --json out.mp4
```

Exit code 0: nothing heard. 1: faults found. 2: the file is silent or could not be read (reason in `error`).
With the MCP server (`wince mcp`), call the tool `listen(path)` instead.

Each fault has `fault`, `start`, `end` (seconds), `confidence` and `message`.

| fault | meaning | fix |
|---|---|---|
| `buried` | voice buried under the music | lower the music while someone speaks (duck by 10 dB or more), or raise the voice |
| `harsh` | voice thin or harsh | remove a high-pass set too high (keep it under 120 Hz) and large boosts at 2-5 kHz; regenerate the voice if the source sounds that way |
| `offbeat` | cut lands off the beat | move the music edit so the beat carries on: skip or repeat whole bars, or cut on a beat |

After a fix, render again and rerun until exit code 0, at most three rounds. Report what is left.

## Limits

- It listens for these three faults only. It does not judge taste, timing of speech, loudness, or picture.
- "nothing wrong heard" is not proof of a good mix.
- It is a small model and can be wrong. If a finding contradicts how the file was built, tell the user
  the time stamp and let them listen.
- It was trained on broken copies of speech and music, so unusual material (singing, sound effects) is less certain.
