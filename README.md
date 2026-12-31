<p align="center"><img src="assets/logo.svg" width="112" alt="wince, a face that just heard something bad"></p>
<h1 align="center">wince</h1>
<p align="center"><b>A small open model that hears what is wrong with your audio, and when.</b><br>
For people who make videos and podcasts, and for the coding agents that now make them too.<br>
Runs on your CPU. Nothing is uploaded.</p>
<p align="center">
<img src="https://img.shields.io/badge/license-MIT-e0245e" alt="MIT license">
<img src="https://img.shields.io/badge/python-3.11%2B-e0245e" alt="Python 3.11 or newer">
<img src="https://img.shields.io/badge/model-10%20MB-e0245e" alt="10 MB model">
<img src="https://img.shields.io/badge/GPU-not%20needed-e0245e" alt="no GPU needed">
</p>

<p align="center"><img src="assets/example.svg" width="760" alt="The waveform of a clip with three marked faults: voice buried under the music, voice sounds thin or harsh, cut lands off the beat"></p>

An agent can render a whole video, but it cannot hear it. It will tell you the video is done while the music drowns the
voice. wince listens to the finished file and answers with a fault and a time, so the agent, or you, can go and fix it.

## What it hears

| fault | what it means |
|---|---|
| `buried` | the music covers the voice |
| `harsh` | the voice is thin or piercing |
| `offbeat` | a cut makes the music lose its beat |

Only three so far. [More are planned](#roadmap), and [you can teach it one](CONTRIBUTING.md#teach-wince-a-new-fault).

## Use it

```sh
uvx wince video.mp4            # run it once, without installing
pip install wince              # or keep it
```

Any audio or video file works, several at once too. The exit code is `0` for clean, `1` for faults found and `2` for a file
that is silent or could not be read, so it fits into a script or a CI job.

`examples/broken.mp3` is the clip from the picture. `examples/clean.mp3` is the same mix without the mistakes.

From Python:

```python
from wince import listen

for fault in listen("video.mp4"):
    print(fault.start, fault.end, fault.fault, fault.confidence)
```

## Give your agent ears

**Any agent with a shell:** `wince --json video.mp4`. Copy [`skills/wince`](skills/wince/SKILL.md) into your skills folder
and it knows when to run it and how to fix what comes back.

<!-- mcp-name: io.github.elyesghazel/wince -->
**MCP:** one tool, `listen(path)`.

```sh
claude mcp add wince -- uvx --from "wince[mcp]" wince mcp
```

```json
{ "mcpServers": { "wince": { "command": "uvx", "args": ["--from", "wince[mcp]", "wince", "mcp"] } } }
```

## How good is it

Tested on 3,000 clips made from songs and voices that were never used for training:

| | wince | existing tools |
|---|---|---|
| buried voice caught | **99.4%** | 3.2% |
| harsh voice caught | **98.0%** | 49.7% |
| cut off the beat caught | **80.3%** | 27.5% |
| good clips flagged by mistake | **4.1%** | 6.7% |

"Existing tools" is [a script](training/baseline.py) that combines Demucs, Silero VAD, a beat tracker and a brightness
measurement, on 1,000 of these clips. It only has to say whether, wince also has to say roughly when. The tools do hear
something: given one broken and one good clip, they pick the broken one 86 to 92% of the time, wince 98 to 99.9%. They
just raise too many false alarms once the limit is set to catch more.

These clips were broken by the same program that made the training clips, so this is the easy test. The harder one is
finished videos, where a finding is probably a false alarm:

- 18 videos kept aside until the end, 11 minutes: **nothing reported**
- 24 videos looked at while building wince, 26 minutes: 20 reports, all in 7 of them. Not checked by ear yet.

## Limits

- It hears three faults. "Nothing wrong heard" does not mean the mix is good.
- It learned from audio that was broken by a program. Real mistakes can sound different.
- The voices it knows are English audiobooks and one German speaker. Shouting, singing and very bright microphones are less sure.
- Rap over a loud beat can pass for a buried voice.
- Cuts are hardest to hear in slow, soft or free music. Without a steady beat there is nothing to be off from.
- Noise that covers a voice, such as wind or an engine, is not music and was never trained.

## How it works

wince learned from good recordings that were broken on purpose, so the time of every mistake is known exactly. Each fault
comes with a harmless twin, the same edit done well, so it learns what sounds bad and not what was edited. One small part
of the network compares the rhythm before and after every moment. Without it, cuts off the beat stay unheard.

The whole story, with a picture: [docs/how-it-works.md](docs/how-it-works.md)

## Train it yourself

Everything is in [`training/`](training): the fault generator, the model, the test and the export. One gaming GPU and one night
are enough. You can continue from the released weights or start from zero.
[CONTRIBUTING.md](CONTRIBUTING.md#train-it-yourself) has the steps.

## Contribute

You do not need a GPU to help.

- **wince was wrong about your file?** [Tell me the time and what you hear.](../../issues/new?template=wrong-answer.yml)
  This is the most useful thing you can send.
- **You know a fault it should hear?** [Suggest it](../../issues/new?template=new-fault.yml), or build it: one function that
  breaks audio, one harmless twin, one test.
- **You have a GPU to spare?** Pick a fault from the roadmap and train it.

[CONTRIBUTING.md](CONTRIBUTING.md) starts with a two-minute setup.

## Roadmap

Not heard yet, roughly in this order:

- [ ] clicks and pops
- [ ] clipping
- [ ] dropouts
- [ ] choppy or robotic AI voice
- [ ] hiss
- [ ] echo

## Related

If wince is not what you need: [LAION Music EARS](https://huggingface.co/laion/humaneness-music-ears) finds codec, noise and
clipping damage in music, [MixJudge](https://github.com/jasonho610/mixjudge-esntl) judges a mix from its separate voice and
music tracks, and [audio-mcp](https://github.com/mshark1/audio-mcp) measures loudness, peaks and hum.

## License

Code and weights are [MIT](LICENSE). The training audio is CC BY, CC0 or public domain:
[music credits](training/MUSIC-CREDITS.tsv), [speech](docs/how-it-works.md#what-it-was-trained-on),
[example clips](examples/README.md).
