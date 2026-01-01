## Files

- `Silvester 2024.flac` starts at 22:37
- `Silvester 2025.flac` starts at 23:13

## Codec

I chose `.flac` to avoid lossy compression.
(Not sure though if that would actually have any negative impact.)
As `.flac` becomes quite big with default settings, those settings should be sufficient:
- FLAC
- Mono
- 1000 Hz
- 32 bits per sample

That reduced a 2:45 hours audio to about 11 MB while the output plot stays basically the same.
 
## TODOs

- maybe iterate over all files (maybe add a `.json` which might also include additional information like recording datetime, location and equipment)
- save plot to file
- align 00:00 into the middle; fill the rest with void.
