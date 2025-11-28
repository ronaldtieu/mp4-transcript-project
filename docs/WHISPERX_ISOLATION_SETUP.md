# WhisperX Isolated Environment Setup

This guide explains how to set up and use WhisperX in an isolated Python 3.10 environment to avoid dependency conflicts with your main project.

## The Problem

WhisperX has specific dependency requirements (PyTorch 2.0-2.1, specific pyannote.audio versions, etc.) that can conflict with other packages in your main environment. This isolation strategy solves that problem.

## The Solution: Two-Step Workflow

1. **Isolated WhisperX Environment** (Python 3.10): Process MP4 → Generate JSON with speaker labels
2. **Main Project** (Python 3.13): Read JSON and use it in your application

---

## Setup Instructions

### Step 1: Set Up the Isolated WhisperX Environment

You already have `venv_py310` created. Now install the dependencies:

```bash
# Activate the Python 3.10 environment
source venv_py310/bin/activate

# Install PyTorch and dependencies first
pip install torch==2.0.1 torchaudio==2.0.2

# Install WhisperX WITHOUT dependencies to avoid conflicts
pip install whisperx --no-deps

# Now install the compatible dependencies
pip install -r whisperx_env_requirements.txt

# Verify installation
python -c "import whisperx; print('WhisperX installed successfully!')"
```

### Step 2: Set Your HuggingFace Token

For speaker diarization, you need a HuggingFace token:

```bash
# Option 1: Export in your shell
export HF_TOKEN="your_token_here"

# Option 2: Add to your .env file (in project root)
echo "HF_TOKEN=your_token_here" >> .env
```

Make sure you've accepted the pyannote model agreements:
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

---

## Usage

### Option 1: Using the Standalone Processor Script

The easiest way to process videos with WhisperX:

```bash
# Activate the Python 3.10 environment
source venv_py310/bin/activate

# Process a video (creates video_whisperx.json)
python whisperx_processor.py samples/ronald_tieu.mp4

# Specify output file and model size
python whisperx_processor.py samples/ronald_tieu.mp4 \
    --output output/transcript.json \
    --model medium \
    --language en

# Disable diarization if you don't need speaker labels
python whisperx_processor.py video.mp4 --no-diarization
```

### Option 2: Using in Your Main Project

After generating the JSON file, you can read it in your main project (Python 3.13 environment):

```python
from transcribers import WhisperXJSONTranscriber

# Read the pre-processed JSON
transcriber = WhisperXJSONTranscriber()
result = transcriber.transcribe("output/ronald_tieu_whisperx.json")

# Access the data
print(f"Text: {result.text}")
print(f"Language: {result.language}")
print(f"Speakers: {result.metadata.get('speakers', [])}")

# Access segments with timestamps and speakers
for segment in result.segments:
    speaker = segment.get('speaker', 'Unknown')
    start = segment.get('start', 0)
    end = segment.get('end', 0)
    text = segment.get('text', '')
    print(f"[{start:.1f}s - {end:.1f}s] {speaker}: {text}")
```

---

## Complete Workflow Example

Here's a complete two-step workflow:

### Step 1: Process with WhisperX (Python 3.10 env)

```bash
# Activate Python 3.10 environment
source venv_py310/bin/activate

# Make sure HF_TOKEN is set
export HF_TOKEN="your_token_here"

# Process your video
python whisperx_processor.py samples/ronald_tieu.mp4 \
    --output output/ronald_tieu_whisperx.json \
    --model base \
    --language en

# Deactivate when done
deactivate
```

This creates `output/ronald_tieu_whisperx.json` with:
- Full transcript with speaker labels
- Segments with timestamps
- Speaker information (SPEAKER_00, SPEAKER_01, etc.)

### Step 2: Use in Main Project (Python 3.13 env)

```bash
# Activate your main environment
source venv/bin/activate

# Now you can use the JSON in your main project
python
```

```python
from transcribers import WhisperXJSONTranscriber

# Read the WhisperX output
transcriber = WhisperXJSONTranscriber()
result = transcriber.transcribe("output/ronald_tieu_whisperx.json")

# Use it like any other transcription result
print(result.text)
print(f"Detected {result.metadata['num_speakers']} speakers")
```

---

## JSON Output Format

The `whisperx_processor.py` generates JSON with this structure:

```json
{
  "input_file": "ronald_tieu.mp4",
  "transcriber": "WhisperX",
  "model_size": "base",
  "language": "en",
  "execution_time": 45.2,
  "diarization_enabled": true,
  "num_speakers": 2,
  "speakers": ["SPEAKER_00", "SPEAKER_01"],
  "full_text": "[SPEAKER_00] Hello everyone... [SPEAKER_01] Thank you...",
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "text": "Hello everyone",
      "speaker": "SPEAKER_00"
    }
  ],
  "metadata": {
    "device": "cpu",
    "compute_type": "int8",
    "timestamp": "2024-11-13 15:30:00"
  }
}
```

---

## Advantages of This Approach

1. **No Dependency Conflicts**: WhisperX runs in its own isolated environment
2. **Reusable Output**: Generate JSON once, use it multiple times in your main project
3. **Version Flexibility**: Main project can use any Python version
4. **Easier Debugging**: Issues are isolated to one environment
5. **Shareable**: JSON files can be shared with teammates without needing WhisperX installed

---

## Troubleshooting

### WhisperX Installation Issues

```bash
# If you get version conflicts, try installing in this order:
source venv_py310/bin/activate
pip install torch==2.0.1 torchaudio==2.0.2
pip install whisperx --no-deps
pip install faster-whisper==0.9.0
pip install transformers==4.35.2
pip install pyannote.audio==3.0.1
```

### Diarization Not Working

Make sure:
1. HF_TOKEN is set: `echo $HF_TOKEN`
2. You've accepted the model agreements on HuggingFace
3. Your token has "Read" access

### CUDA/GPU Issues

If you have a GPU but it's not being detected:

```bash
# Check PyTorch CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# If False, you may need to reinstall PyTorch with CUDA support
# Visit: https://pytorch.org/get-started/locally/
```

---

## Advanced: Batch Processing

Process multiple videos at once:

```bash
#!/bin/bash
# batch_process.sh

source venv_py310/bin/activate

for video in samples/*.mp4; do
    echo "Processing $video..."
    python whisperx_processor.py "$video" \
        --model base \
        --output "output/$(basename "$video" .mp4)_whisperx.json"
done

deactivate
```

---

## Quick Reference

```bash
# Python 3.10 env (for WhisperX processing)
source venv_py310/bin/activate
python whisperx_processor.py input.mp4 --output output.json
deactivate

# Main env (for using the results)
source venv/bin/activate
python your_script.py  # Use WhisperXJSONTranscriber to read JSON
```

---

## Questions?

- WhisperX docs: https://github.com/m-bain/whisperX
- Pyannote.audio: https://github.com/pyannote/pyannote-audio
- HuggingFace tokens: https://huggingface.co/settings/tokens
