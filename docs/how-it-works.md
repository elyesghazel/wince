# How wince works

```
file -> mono 24 kHz -> log-mel picture -> small network -> 25 scores per second and fault -> spans over a limit
```

## Teaching by breaking things

There is no public collection of badly mixed audio with the exact time of every mistake. So wince makes its own:
it takes good recordings and breaks them on purpose. The program did the damage, so it knows what is wrong and when,
down to the frame. The clips are made while it trains, so it never gets the same one twice.

A network trained this way likes to cheat. It learns "this was edited" instead of "this sounds bad". Every fault
therefore has a **harmless twin** that goes through the same processing:

| fault | broken on purpose | harmless twin |
|---|---|---|
| `buried` | voice 2 to 12 dB under the music, in the range where speech is understood | the same mix with the voice 7 to 24 dB over it, music that swells in pauses, starts late or fades out |
| `harsh` | an EQ that removes the body and lifts 2-6 kHz until the voice ends up piercing | the same EQ used with care, or one that makes the voice dull or boomy |
| `offbeat` | a cut after which the beat is off by 20 to 80% | a cut that skips or repeats whole bars, with the same crossfade |

What counts for `harsh` is how the voice ends up, not how far a knob was turned. The first version got this wrong: its
training voices were audiobooks, which are dull, so it called ordinary bright video voices harsh. The limit now comes
from measuring finished videos.

Clips between good and bad are left out of the training: 7 dB is fine, -2 dB is not, and in between people disagree.

## Hearing a cut that is off the beat

A normal network did badly here. It caught 3% of the cuts while hardly ever raising a false alarm, and a
beat tracker with a hand-written rule was not much better.

The fix is one small part of the network, `Seam` in [`training/model.py`](../training/model.py). For every moment it asks:
how alike are two sounds that lie a certain time apart?

- **both before the moment, or both after it:** peaks at one beat, two beats, three beats
- **one before, one after:** the same peaks if the beat carries on. After a bad cut they move by exactly the slip.

![Similarity over time gap for a cut on the beat and a cut off the beat](seam.svg)

The three curves are computed for every 20 ms and every gap up to 2 s from running totals, which costs almost nothing.
The network only has to see whether the peaks line up. With this part, the same training time took the score for
telling a clip with a bad cut from one without from 0.67 to 0.93 (1.0 is perfect, 0.5 is guessing).

While training, the network also taps along: it predicts where the beats are. That output is thrown away afterwards.

## The network

| part | job |
|---|---|
| 96-band log-mel, 10 ms steps | the picture. Its average is removed, so loudness alone is never a fault |
| 4 convolution blocks | small patterns: consonants, drum hits, tone |
| `Seam` | compares the rhythm before and after every moment |
| 4 transformer layers and a GRU | context over 12 s |
| output | one score per fault every 40 ms |

2.6 million weights, 10 MB as ONNX, runs on a CPU. Long files are read in overlapping 12 s windows, so memory use
stays flat.

The limit for each fault is set on validation clips: at most 1.5% of the good ones may go over it, and it is never below
0.5.

## What it was trained on

- **Music:** 4,898 songs from the [Free Music Archive dataset](https://github.com/mdeff/fma), only CC BY, CC0 and public
  domain. Credits: [`training/MUSIC-CREDITS.tsv`](../training/MUSIC-CREDITS.tsv).
- **Speech:** [LibriTTS-R](https://www.openslr.org/141/) and [LibriTTS](https://www.openslr.org/60/) (CC BY 4.0),
  [Thorsten-Voice](https://www.openslr.org/95/) (CC0, German).
- Beat labels come from [beat_this](https://github.com/CPJKU/beat_this) (MIT).

No non-commercial, no-derivatives or scraped audio. Songs under share-alike licences were used for testing only. No artist
or speaker appears in both training and test.
