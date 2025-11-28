# Video/Audio Transcription Tool with WhisperX

A professional CLI tool for transcribing video and audio files using WhisperX with speaker diarization and parallel processing support.

## Features

- **Smart Auto Mode** - Automatically selects optimal processing mode based on video length
- **Parallel Processing** - Fast transcription with chunking for long videos (~42 min for 1hr video)
- **Single-Pass Mode** - High accuracy transcription for shorter videos (~78 min for 1hr video)
- **Speaker Diarization** - Identify and label different speakers using pyannote.audio
- **Multiple Models** - Support for tiny, base, small, medium, and large Whisper models
- **Comparison Tools** - Compare transcription accuracy with detailed metrics (WER, speaker accuracy)
- **Metadata Viewer** - View transcript statistics and information

## Quick Start

### Prerequisites

- Python 3.10+
- FFmpeg (for audio/video processing)
- HuggingFace account (for speaker diarization)

```bash
# Install FFmpeg (macOS)
brew install ffmpeg

# Install FFmpeg (Ubuntu/Debian)
sudo apt-get install ffmpeg
```

### Installation

1. **Clone the repository**

```bash
git clone <repository-url>
cd mp4_transcript_project
```

2. **Create virtual environment**

```bash
python3.10 -m venv venv_whisperx_clean
source venv_whisperx_clean/bin/activate
```

3. **Install dependencies**

```bash
pip install -r whisperx_env_requirements.txt
pip install --no-deps git+https://github.com/m-bain/whisperX.git
```

4. **Set up HuggingFace token** (required for speaker diarization)

Create a `.env` file in the project root:

```bash
echo "HF_TOKEN=your_huggingface_token_here" > .env
```

Get your token from: https://huggingface.co/settings/tokens

You'll also need to accept the terms for these models:
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

5. **Make CLI commands executable** (optional, for convenience)

```bash
chmod +x bin/*

# Add to PATH (optional)
export PATH="$PWD/bin:$PATH"
```

## CLI Commands

The project includes four main CLI commands:

### 1. `transcribe` - Transcribe video/audio files

```bash
# Basic usage (auto mode)
bin/transcribe video.mp4

# Fast parallel processing (12 chunks)
bin/transcribe video.mp4 --chunks 12 --diarize

# High accuracy single-pass
bin/transcribe video.mp4 --mode single

# Custom settings
bin/transcribe video.mp4 --model medium --language en --diarize -o output.json
```

**Options:**
- `--mode <single|parallel>` - Force processing mode (auto-detect by default)
- `--chunks <N>` - Number of chunks for parallel mode (e.g., 12, 14, 16)
- `--chunk-duration <seconds>` - Chunk duration in seconds (e.g., 300)
- `--model <size>` - Whisper model: tiny, base, small, medium, large
- `--diarize` - Enable speaker diarization
- `--no-diarize` - Disable speaker diarization
- `--language <code>` - Language code (e.g., en, es, fr)
- `-o, --output <file>` - Output JSON file path
- `--workers <N>` - Max parallel workers

### 2. `info` - View transcript metadata

```bash
# Show all information
bin/info transcript.json

# Show speaker breakdown
bin/info transcript.json --speakers

# Show segment statistics
bin/info transcript.json --segments

# Show text preview
bin/info transcript.json --text
```

### 3. `compare` - Compare transcription accuracy

```bash
# Basic comparison
bin/compare reference.json test.json

# Detailed accuracy analysis (WER, speaker accuracy)
bin/compare reference.json test.json --detailed

# Save report to file
bin/compare reference.json test.json --detailed -o report.json
```

### 4. `help` - View comprehensive usage guide

```bash
bin/help
```

## Usage Examples

### Example 1: Quick Transcription

```bash
# Transcribe with auto mode
bin/transcribe my_video.mp4

# Output: output/my_video.json
```

### Example 2: Fast Parallel Processing

```bash
# Transcribe 1-hour video in ~42 minutes with 12 chunks
bin/transcribe long_video.mp4 --chunks 12 --diarize
```

### Example 3: High Accuracy Transcription

```bash
# Single-pass for best accuracy
bin/transcribe interview.mp4 --mode single --model medium
```

### Example 4: Compare Different Approaches

```bash
# Transcribe with both methods
bin/transcribe video.mp4 --mode single -o single.json
bin/transcribe video.mp4 --chunks 12 -o parallel.json

# Compare accuracy
bin/compare single.json parallel.json --detailed
```

### Example 5: View Transcript Info

```bash
# View all metadata
bin/info output/video.json

# Check speaker breakdown
bin/info output/video.json --speakers
```

## Performance Benchmarks

Based on testing with a 1-hour video (GMT recording):

| Mode | Time | WER | Speaker Accuracy | Best For |
|------|------|-----|------------------|----------|
| **Single** | ~78 min | Lowest | Highest | Best accuracy, short videos |
| **Parallel (12 chunks)** | ~42 min | 14.69% | Good | Balanced speed/accuracy |
| **Parallel (14 chunks)** | ~40 min | 15.44% | Good | Faster, slight accuracy loss |

**Recommendations:**
- Videos < 10 minutes: Use `--mode single` (most accurate)
- Videos > 10 minutes: Use `--chunks 12` (good balance)
- Need speed: Use `--chunks 14` or `--no-diarize`

## Output Format

Transcriptions are saved as JSON files with the following structure:

```json
{
  "input_file": "video.mp4",
  "transcriber": "parallel" or "single",
  "model_size": "base",
  "language": "en",
  "execution_time": 2543.5,
  "diarization_enabled": true,
  "num_speakers": 3,
  "speakers": ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"],
  "num_chunks": 12,
  "segments": [
    {
      "start": 0.0,
      "end": 5.2,
      "text": "Hello, welcome to the meeting.",
      "speaker": "SPEAKER_00"
    }
  ],
  "full_text": "Complete transcript text..."
}
```

## Project Structure

```
mp4_transcript_project/
├── bin/                      # CLI commands
│   ├── transcribe           # Main transcription CLI
│   ├── info                 # Metadata viewer
│   ├── compare              # Comparison tool
│   └── help                 # Usage guide
├── src/                      # Python modules
│   ├── parallel_transcriber.py
│   ├── whisperx_processor.py
│   ├── compare_recordings.py
│   └── compare_video_vs_parallel.py
├── docs/                     # Documentation
│   ├── DIARIZATION_GUIDE.md
│   ├── PARALLEL_TRANSCRIPTION.md
│   ├── QUICK_START_PARALLEL.md
│   └── WHISPERX_ISOLATION_SETUP.md
├── output/                   # Transcription outputs
├── comparisons/              # Comparison results
├── samples/                  # Sample files
├── venv_whisperx_clean/      # Virtual environment
├── requirements.txt          # Main dependencies
├── whisperx_env_requirements.txt  # WhisperX-specific deps
└── README.md                # This file
```

## Environment Variables

Create a `.env` file in the project root:

```bash
# Required for speaker diarization
HF_TOKEN=your_huggingface_token_here
```

## Troubleshooting

### "Virtual environment not found"

```bash
# Create the virtual environment
python3.10 -m venv venv_whisperx_clean
source venv_whisperx_clean/bin/activate
pip install -r whisperx_env_requirements.txt
```

### "FFmpeg not found"

```bash
# Install FFmpeg
brew install ffmpeg  # macOS
sudo apt-get install ffmpeg  # Linux
```

### Speaker diarization not working

1. Set HF_TOKEN in `.env` file
2. Accept terms at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0

### Out of memory errors

Try using:
- Smaller model: `--model tiny` or `--model base`
- Disable diarization: `--no-diarize`
- Fewer chunks: `--chunks 8`

## Advanced Usage

### Custom Chunk Configuration

```bash
# By number of chunks
bin/transcribe video.mp4 --chunks 16

# By chunk duration (seconds)
bin/transcribe video.mp4 --chunk-duration 300  # 5-minute chunks
```

### Language-Specific Transcription

```bash
bin/transcribe video.mp4 --language es --model medium
```

### Batch Processing

```bash
# Process multiple files
for file in samples/*.mp4; do
  bin/transcribe "$file" --chunks 12 --diarize
done
```

### Comparison Workflow

```bash
# 1. Create reference transcription
bin/transcribe video.mp4 --mode single -o reference.json

# 2. Test different configurations
bin/transcribe video.mp4 --chunks 12 -o test_12chunks.json
bin/transcribe video.mp4 --chunks 16 -o test_16chunks.json

# 3. Compare accuracy
bin/compare reference.json test_12chunks.json --detailed
bin/compare reference.json test_16chunks.json --detailed
```

## GPU Support

The project supports GPU acceleration on:
- **macOS**: Apple Silicon MPS (Metal Performance Shaders)
- **Linux/Windows**: NVIDIA CUDA

GPU is automatically detected and used when available. This can provide 2-3x speedup over CPU.

To verify GPU support:

```bash
source venv_whisperx_clean/bin/activate
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False)"
```

## Dependencies

Main dependencies (see `whisperx_env_requirements.txt` for full list):

- **WhisperX** - Advanced Whisper implementation
- **PyTorch** - Deep learning framework
- **pyannote.audio** - Speaker diarization
- **faster-whisper** - Fast transcription backend
- **ffmpeg-python** - Audio/video processing

## Contributing

Contributions are welcome! Areas for improvement:
- Additional output formats (SRT, VTT, TXT)
- Batch processing CLI
- GPU optimization
- Alternative diarization models

## License

This project uses WhisperX and related libraries, each with their own licenses:
- WhisperX: BSD License
- PyTorch: BSD License
- pyannote.audio: MIT License

## References

- [WhisperX](https://github.com/m-bain/whisperX)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- [faster-whisper](https://github.com/guillaumekln/faster-whisper)

## Support

For issues, questions, or feature requests, please refer to the documentation in the `docs/` directory or run:

```bash
bin/help
```
