# Quick Start: Parallel Transcription

## TL;DR - Get Started in 30 Seconds

```bash
# 1. Activate your WhisperX environment (Python 3.10)
source venv_whisperx_clean/bin/activate  # or venv_torch21

# 2. Run parallel transcription on your video
python parallel_transcriber.py samples/your_video.mp4

# That's it! Your transcription will be saved to: your_video_parallel.json
```

## Basic Examples

### Example 1: Transcribe a 60-minute video with 10-minute chunks (default)

```bash
python parallel_transcriber.py samples/keshi_podcast.mp4
```

This will:
- Split the video into ~6 chunks of 10 minutes each
- Transcribe all chunks in parallel
- Merge them into one complete transcript
- Save to `keshi_podcast_parallel.json`

### Example 2: Use 8-minute chunks instead

```bash
python parallel_transcriber.py samples/keshi_podcast.mp4 --chunk-duration 480
```

### Example 3: Faster processing with tiny model

```bash
python parallel_transcriber.py samples/keshi_podcast.mp4 --model tiny
```

### Example 4: Use the integrated whisperx_processor.py

```bash
python whisperx_processor.py samples/keshi_podcast.mp4 --parallel
```

## How Much Faster Is It?

For a 60-minute video on a typical 8-core machine:
- **Without parallelization**: ~45-60 minutes
- **With parallelization** (10-min chunks): ~8-15 minutes

**Speed boost: 3-6x faster!**

## Recommended Settings

### For maximum speed:
```bash
python parallel_transcriber.py video.mp4 --model tiny --chunk-duration 480
```

### For best accuracy:
```bash
python parallel_transcriber.py video.mp4 --model medium --chunk-duration 600
```

### For balanced performance:
```bash
python parallel_transcriber.py video.mp4 --model base --chunk-duration 600
```

## Common Options

| Option | What it does | Example |
|--------|-------------|---------|
| `--chunk-duration 480` | Use 8-minute chunks | Faster startup, more parallel |
| `--chunk-duration 600` | Use 10-minute chunks (default) | Good balance |
| `--model tiny` | Fastest, lower quality | Quick testing |
| `--model base` | Good balance (default) | Most use cases |
| `--model medium` | Better accuracy, slower | Important content |
| `--max-workers 4` | Limit to 4 parallel processes | Leave CPU for other tasks |
| `-o output.json` | Specify output file | Custom naming |
| `--language en` | Force English | Avoid auto-detect |

## What You'll See

The script will show you progress through these stages:

```
[1/3] Splitting video into chunks...
  Creating chunk 1/6: 0.0s - 600.0s ✓
  Creating chunk 2/6: 600.0s - 1200.0s ✓
  ...

[2/3] Transcribing chunks in parallel (auto workers)...
  [Chunk 0] Loading model...
  [Chunk 1] Loading model...
  [Chunk 2] Loading model...
  ...

[3/3] Merging chunk results...
  ✓ Results merged

✓ PARALLEL TRANSCRIPTION COMPLETE
Total execution time: 542.3s (9.0 minutes)
```

## Testing Your Setup

Run this to test with a small video (60 seconds):

```bash
python test_parallel.py
```

This will verify everything is working correctly before processing larger videos.

## Troubleshooting

**Problem: "ffmpeg not found"**
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt-get install ffmpeg
```

**Problem: Slow or sequential processing**
- Check you're using `--parallel` flag
- Verify `--max-workers` isn't set to 1
- Make sure you have multiple CPU cores

**Problem: Out of memory**
```bash
# Use smaller model and fewer workers
python parallel_transcriber.py video.mp4 --model tiny --max-workers 2
```

## Next Steps

For more detailed information, see:
- [PARALLEL_TRANSCRIPTION.md](PARALLEL_TRANSCRIPTION.md) - Complete documentation
- [README.md](README.md) - Project overview

## Quick Comparison

| Method | Command | When to Use |
|--------|---------|-------------|
| **Parallel (new)** | `python parallel_transcriber.py video.mp4` | Long videos (20+ min), multi-core CPU |
| **Standard** | `python whisperx_processor.py video.mp4` | Short videos, diarization needed |

---

**Pro tip**: For a 60-minute video, parallel mode with 8-10 minute chunks typically provides the best balance of speed and efficiency!
