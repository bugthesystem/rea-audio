# The genres

`rea-audio generate --style <genre>` plans a track in one of ten genres. Each has its own form, tempo range, progressions, sound and loudness, so it needs no reference track. Give it a breakdown folder and the result is mastered towards that track's balance.

Neither SoundCloud nor Spotify publishes a ranked top ten of genres that we could find. This list is our pick from what was most streamed or growing in 2026. The figures measure different things, so they can't be compared with each other.

| Style | Genre | Why it's here |
|---|---|---|
| `hiphop` | Hip-hop | With R&B, the most streamed in the US: 180.3 billion streams in the first half of 2026 ([Luminate, via ABC News](https://abcnews.com/Entertainment/wireStory/latin-country-surge-us-music-streamed-134776522)) |
| `rnb` | R&B | Counted with hip-hop above |
| `rock` | Rock | 137.2 billion US streams, same source |
| `pop` | Pop | 87.8 billion US streams, same source |
| `country` | Country | 63.8 billion US streams, same source |
| `reggaeton` | Reggaeton | Mexican reggaeton plays up 81% on SoundCloud ([Magnetic](https://magneticmag.com/2026/02/soundcloud-2026-music-intelligence-report/)) |
| `house` | Tech house | Minimal tech house up 18-19% in US streams on SoundCloud ([Mixmag Asia](https://mixmag.asia/read/soundcloud-2026-music-intelligence-report-electronic-music-growth-news)); Spotify's editors report "monumental growth" for house ([PPC Land](https://ppc.land/spotifys-editors-say-2026-belonged-to-niches-not-one-shared-mainstream/)) |
| `ukgarage` | UK garage | Up 18-19% in US streams on SoundCloud (Mixmag Asia) |
| `dubstep` | Dubstep | Up 35% in US streams on SoundCloud (Mixmag Asia) |
| `bailefunk` | Baile funk | Named among SoundCloud's rising scenes (Mixmag Asia) |

## Hypnotic techno

`hypnotic` is an eleventh, built from measurement instead of charts. We compared a relentless techno reference with a track of our own that felt weaker (`rea-audio compare`). In the reference the kick was missing from 0.6% of bars, against 16.3% in ours; the level moved 1.3 dB from bar to bar, against 10.5; and 14.8% of the pattern changed each bar, against 5.8%. So this plan has no breakdowns, stays on one note and asks for a small change every bar. Give it a reference folder and the master follows that track's tone and stereo width.

`techno`, `melodic` and `hightech` are planned from reference tracks instead, with `--library` or two or more breakdowns.

All ten are instrumental for now. The plans live in [`rea_audio/genres.py`](../rea_audio/genres.py).
