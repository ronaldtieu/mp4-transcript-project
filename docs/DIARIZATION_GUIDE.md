# Speaker Diarization Guide

This guide explains how to use speaker diarization with WhisperX to identify different speakers in your audio/video files.

## What is Speaker Diarization?

Speaker diarization automatically identifies "who spoke when" in an audio recording. It labels different speakers as SPEAKER_00, SPEAKER_01, etc.

## Prerequisites

### 1. Get a HuggingFace Token

Diarization requires a HuggingFace account and token:

1. Go to https://huggingface.co/ and create a free account
2. Accept the user agreement for the pyannote models:
   - Visit: https://huggingface.co/pyannote/speaker-diarization-3.1
   - Click "Agree and access repository"
   - Visit: https://huggingface.co/pyannote/segmentation-3.0
   - Click "Agree and access repository"
3. Generate an access token:
   - Go to https://huggingface.co/settings/tokens
   - Click "New token"
   - Give it a name (e.g., "whisperx-diarization")
   - Select "Read" access
   - Copy the token

### 2. Set Your Token

You have two options:

**Option A: Environment Variable (Recommended)**
```bash
export HF_TOKEN="your_token_here"
```

Or add to your `.env` file:
```
HF_TOKEN=your_token_here
```

**Option B: Pass directly in code**
```python
from transcribers import WhisperXTranscriber

transcriber = WhisperXTranscriber(
    model_size="base",
    hf_token="your_token_here"
)
```

## Usage

### Command Line

Run WhisperX with diarization on your Zoom recording:

```bash
# Make sure HF_TOKEN is set
export HF_TOKEN="your_token_here"

# Run with WhisperX only
python compare.py samples/ronald_tieu.mp4 --transcribers whisperx
```

### Programmatic Usage

```python
from transcribers import WhisperXTranscriber

# Initialize with diarization enabled (default)
transcriber = WhisperXTranscriber(model_size="base")

# Transcribe
result = transcriber.transcribe_with_timing("samples/ronald_tieu.mp4")

# Access speaker information
print(f"Number of speakers detected: {result.metadata.get('num_speakers', 'N/A')}")
print(f"Speakers: {result.metadata.get('speakers', [])}")

# Print transcript with speaker labels
print(result.text)
# Output: [SPEAKER_00] Hello everyone [SPEAKER_01] Hi, thanks for joining ...

# Access individual segments with speakers
for segment in result.segments:
    speaker = segment.get('speaker', 'Unknown')
    text = segment.get('text', '')
    start = segment.get('start', 0)
    end = segment.get('end', 0)
    print(f"[{start:.2f}s - {end:.2f}s] {speaker}: {text}")
```

### Disable Diarization

If you want to use WhisperX without diarization:

```python
transcriber = WhisperXTranscriber(
    model_size="base",
    enable_diarization=False
)
```

## Output Format

### Transcript Text
The transcript will include speaker labels:
```
[SPEAKER_00] Hello, how are you? [SPEAKER_01] I'm doing great, thanks for asking! [SPEAKER_00] That's wonderful to hear.
```

### Segments JSON
Each segment includes speaker information:
```json
{
  "start": 0.0,
  "end": 5.0,
  "text": "Hello, how are you?",
  "speaker": "SPEAKER_00"
}
```

### Metadata
The result includes:
- `num_speakers`: Total number of speakers detected
- `speakers`: List of speaker IDs (e.g., ["SPEAKER_00", "SPEAKER_01"])
- `diarization_enabled`: Whether diarization was performed

## Limitations

1. **Speaker Labels**: Speakers are labeled as SPEAKER_00, SPEAKER_01, etc. The system doesn't know actual names.
2. **Overlapping Speech**: When multiple people talk simultaneously, accuracy decreases.
3. **Short Utterances**: Very brief speech segments may be harder to assign correctly.
4. **Similar Voices**: People with very similar voices may occasionally be confused.

## Performance

Diarization adds extra processing time:
- Alignment: ~10-20% overhead
- Diarization: ~30-50% overhead
- Total: Expect 1.5-2x the time compared to transcription-only

For a 10-minute Zoom recording, expect:
- Transcription only: ~1-2 minutes
- With diarization: ~2-4 minutes

## Troubleshooting

### "No HuggingFace token provided"
- Make sure you've set the `HF_TOKEN` environment variable
- Or pass `hf_token` parameter when initializing

### "Could not load diarization model"
- Verify you've accepted the pyannote model agreements on HuggingFace
- Check that your token has "Read" access
- Ensure you're connected to the internet

### Poor speaker separation
- Try using a larger model size (e.g., "small" or "medium")
- Ensure good audio quality in the recording
- Check that speakers have distinct voices

## Example: Transcribe a Zoom Meeting

```bash
# Set your token
export HF_TOKEN="your_token_here"

# Transcribe with speaker identification
python compare.py samples/ronald_tieu.mp4 --transcribers whisperx --language en

# Check the output file
cat output/ronald_tieu_whisperx_*.txt
```

The output will show which speaker said what throughout the meeting!
