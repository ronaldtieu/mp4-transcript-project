# Parallel Video Transcription

This guide explains how to use the parallel transcription feature for faster processing of long videos.

## Overview

The parallel transcription mode splits your video into smaller chunks (default: 10 minutes each), transcribes them simultaneously using multiple CPU cores, and then merges the results into a single complete transcript. This can significantly speed up transcription of long videos.

## Performance Benefits

For a 60-minute video:
- **Standard mode**: Processes sequentially, ~60 minutes
- **Parallel mode**: Splits into 6 chunks, processes simultaneously, potentially ~10-15 minutes (depending on CPU cores)

The speedup is roughly proportional to the number of CPU cores available.

## Usage

### Option 1: Using the standalone script

```bash
# Basic usage with default settings (10-minute chunks)
python parallel_transcriber.py your_video.mp4

# Customize chunk duration (8 minutes = 480 seconds)
python parallel_transcriber.py your_video.mp4 --chunk-duration 480

# Use a specific model and output file
python parallel_transcriber.py your_video.mp4 --model medium -o output.json

# Limit the number of parallel workers
python parallel_transcriber.py your_video.mp4 --max-workers 4

# Enable speaker diarization (slower but identifies speakers)
python parallel_transcriber.py your_video.mp4 --diarization --hf-token YOUR_HF_TOKEN
```

### Option 2: Using the integrated whisperx_processor.py

```bash
# Enable parallel mode with the --parallel flag
python whisperx_processor.py your_video.mp4 --parallel

# Customize chunk duration and workers
python whisperx_processor.py your_video.mp4 --parallel --chunk-duration 480 --max-workers 4

# Use with specific model
python whisperx_processor.py your_video.mp4 --parallel --model medium
```

### Option 3: Using with the Python 3.10 virtual environment (for WhisperX)

```bash
# Activate the WhisperX environment
source venv_whisperx_clean/bin/activate

# Run parallel transcription
python parallel_transcriber.py samples/your_video.mp4
```

## Parameters

### Core Parameters

- `input`: Path to your video/audio file (required)
- `-o, --output`: Output JSON file path (default: `<input>_parallel.json`)
- `-m, --model`: Whisper model size - `tiny`, `base`, `small`, `medium`, `large` (default: `base`)
- `-l, --language`: Language code like `en`, `es`, `fr` (auto-detected if not specified)

### Parallel Processing Parameters

- `--chunk-duration`: Duration of each chunk in seconds (default: 600 = 10 minutes)
  - Smaller chunks = more parallelism but more overhead
  - Larger chunks = less overhead but less parallelism
  - Recommended: 480-600 seconds (8-10 minutes)

- `--max-workers`: Maximum number of parallel workers (default: number of CPU cores)
  - Set lower if you want to use your computer for other tasks
  - Set to 1 for sequential processing (defeats the purpose though!)

### Optional Features

- `--diarization`: Enable speaker diarization (identifies who is speaking)
  - Note: Diarization is slower and may reduce parallelization benefits
  - Requires HuggingFace token

- `--hf-token`: HuggingFace authentication token (for diarization)
  - Can also be set via `HF_TOKEN` environment variable

- `--keep-chunks`: Keep the temporary chunk files after processing (for debugging)

## Examples

### Example 1: Fast transcription of a 1-hour video

```bash
# Use tiny model for speed, 8-minute chunks
python parallel_transcriber.py lecture.mp4 --model tiny --chunk-duration 480
```

### Example 2: High-quality transcription with language hint

```bash
# Use medium model, specify English, 10-minute chunks
python parallel_transcriber.py interview.mp4 --model medium --language en
```

### Example 3: Transcription with speaker identification

```bash
# Enable diarization to identify speakers
export HF_TOKEN="your_huggingface_token_here"
python parallel_transcriber.py meeting.mp4 --diarization
```

### Example 4: Conservative resource usage

```bash
# Limit to 2 workers, longer chunks to reduce overhead
python parallel_transcriber.py video.mp4 --max-workers 2 --chunk-duration 900
```

## Output Format

The output JSON file has the same structure as the standard WhisperX output:

```json
{
  "input_file": "your_video.mp4",
  "transcriber": "WhisperX (Parallel)",
  "model_size": "base",
  "language": "en",
  "execution_time": 123.45,
  "num_chunks": 6,
  "diarization_enabled": false,
  "full_text": "Complete transcript...",
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "text": "First segment text",
      "speaker": "SPEAKER_00"  // Only if diarization enabled
    }
    // ... more segments
  ],
  "metadata": {
    "processing_mode": "parallel",
    "timestamp": "2025-11-17 12:00:00"
  }
}
```

## How It Works

1. **Video Splitting**: The video is split into chunks using `ffmpeg` with `-c copy` (no re-encoding, very fast)

2. **Parallel Transcription**: Each chunk is transcribed in a separate process using WhisperX

3. **Timestamp Adjustment**: Timestamps in each chunk are adjusted to reflect their position in the original video

4. **Merging**: All transcriptions are merged into a single JSON output with continuous timestamps

5. **Cleanup**: Temporary chunk files are automatically deleted (unless `--keep-chunks` is used)

## Tips for Best Performance

1. **Choose appropriate chunk size**:
   - 8-10 minutes is usually optimal
   - Too small (< 5 min): More overhead from splitting/merging
   - Too large (> 15 min): Less parallelization benefit

2. **Model selection**:
   - `tiny`: Fastest, lower accuracy
   - `base`: Good balance for most use cases
   - `medium`/`large`: Better accuracy, slower

3. **Worker count**:
   - Default (auto) works well for most cases
   - Set to number of CPU cores for maximum speed
   - Set lower if you need CPU for other tasks

4. **Diarization considerations**:
   - Diarization is slow and reduces parallelization benefits
   - Consider running without diarization first for speed
   - Add diarization in a second pass if needed

## Troubleshooting

### "ffmpeg not found"
Install ffmpeg: `brew install ffmpeg` (macOS) or `apt-get install ffmpeg` (Linux)

### "Out of memory" errors
- Use a smaller model (`tiny` or `base`)
- Reduce `--max-workers` to limit memory usage
- Increase `--chunk-duration` to create fewer chunks

### Chunks transcribing sequentially instead of in parallel
- Check that you have multiple CPU cores available
- Verify `--max-workers` is not set to 1
- Check system resource monitor during processing

### Different language detected in different chunks
- Specify language explicitly with `--language en`
- Use longer chunks to provide more context

## Comparison: Parallel vs Standard Mode

| Feature | Standard Mode | Parallel Mode |
|---------|--------------|---------------|
| Speed | Baseline | 3-6x faster* |
| Resource Usage | Low | Higher (multi-core) |
| Memory Usage | Moderate | Higher |
| Complexity | Simple | More complex |
| Best For | Short videos, single-core systems | Long videos, multi-core systems |

*Speed improvement depends on number of CPU cores and chunk size

## Requirements

- Python 3.10 (for WhisperX compatibility)
- ffmpeg (for video splitting)
- WhisperX and dependencies
- Multi-core CPU (for best performance)

## When to Use Parallel Mode

**Use parallel mode when:**
- Video is longer than 20-30 minutes
- You have a multi-core CPU (4+ cores recommended)
- You want faster results
- You're not using diarization (or accept slower diarization)

**Use standard mode when:**
- Video is short (< 10 minutes)
- You have limited CPU cores
- You need speaker diarization and maximum accuracy
- You want to minimize resource usage
