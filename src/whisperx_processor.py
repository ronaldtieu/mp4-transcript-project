#!/usr/bin/env python
"""
Standalone WhisperX processor for MP4 → JSON conversion.
This script should be run in the isolated Python 3.10 environment.

Usage:
    python whisperx_processor.py input.mp4 [--output output.json] [--model base] [--language en]
"""
import argparse
import json
import os
import sys
import time
import threading
from pathlib import Path
from typing import Optional

import whisperx
import torch


class ProgressMonitor:
    """Monitor and display progress for long-running operations."""

    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.start_time = None
        self.stop_flag = False
        self.thread = None

    def start(self):
        """Start the progress monitor in a background thread."""
        self.start_time = time.time()
        self.stop_flag = False
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the progress monitor."""
        self.stop_flag = True
        if self.thread:
            self.thread.join(timeout=1)
        elapsed = time.time() - self.start_time if self.start_time else 0
        return elapsed

    def _monitor(self):
        """Background thread that prints elapsed time periodically."""
        spinner = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        idx = 0
        while not self.stop_flag:
            elapsed = time.time() - self.start_time
            mins, secs = divmod(int(elapsed), 60)
            # Print on same line with carriage return
            print(f"\r  {spinner[idx % len(spinner)]} {self.operation_name}... [Elapsed: {mins}m {secs:02d}s]",
                  end='', flush=True)
            idx += 1
            time.sleep(0.5)
        print()  # New line after stopping


def get_audio_duration(file_path: str) -> float:
    """Get duration of audio/video file in seconds."""
    try:
        import subprocess
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries',
             'format=duration', '-of',
             'default=noprint_wrappers=1:nokey=1', file_path],
            capture_output=True, text=True, timeout=10
        )
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def format_time(seconds: float) -> str:
    """Format seconds into human-readable time string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(seconds), 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m {secs:02d}s"


def print_step(step_num: int, total_steps: int, message: str):
    """Print a formatted step indicator."""
    print(f"\n[{step_num}/{total_steps}] {message}")


def process_video(
    input_path: str,
    output_path: Optional[str] = None,
    model_size: str = "base",
    language: Optional[str] = None,
    enable_diarization: bool = True,
    hf_token: Optional[str] = None
) -> dict:
    """
    Process a video/audio file with WhisperX and return structured JSON.

    Args:
        input_path: Path to input video/audio file
        output_path: Optional path to save JSON output
        model_size: Whisper model size (tiny, base, small, medium, large)
        language: Optional language code (e.g., 'en', 'es')
        enable_diarization: Whether to enable speaker diarization
        hf_token: HuggingFace token for diarization (or use HF_TOKEN env var)

    Returns:
        Dictionary containing transcription results
    """
    start_time = time.time()

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    # Get file info
    file_size = Path(input_path).stat().st_size / (1024 * 1024)  # MB
    duration = get_audio_duration(input_path)

    print(f"\n{'='*70}")
    print(f"Processing: {input_path}")
    print(f"File Size: {file_size:.1f} MB")
    if duration > 0:
        print(f"Duration: {format_time(duration)}")
    print(f"Device: {device}, Model: {model_size}")
    print(f"{'='*70}")

    total_steps = 6 if enable_diarization and hf_token else 5

    # Get HF token
    hf_token = hf_token or os.getenv("HF_TOKEN")

    # Step 1: Load model
    print_step(1, total_steps, "Loading WhisperX model")
    monitor = ProgressMonitor(f"Loading {model_size} model")
    monitor.start()
    model = whisperx.load_model(
        model_size,
        device,
        compute_type=compute_type
    )
    elapsed = monitor.stop()
    print(f"  ✓ Model loaded ({format_time(elapsed)})")

    # Step 2: Load audio
    print_step(2, total_steps, "Loading audio")
    monitor = ProgressMonitor("Loading audio")
    monitor.start()
    audio = whisperx.load_audio(input_path)
    elapsed = monitor.stop()
    print(f"  ✓ Audio loaded ({format_time(elapsed)})")

    # Step 3: Transcribe
    print_step(3, total_steps, "Transcribing audio")
    monitor = ProgressMonitor("Transcribing")
    monitor.start()
    result = model.transcribe(
        audio,
        batch_size=16,
        language=language
    )
    elapsed = monitor.stop()
    detected_language = result.get('language', language or 'unknown')
    print(f"  ✓ Transcription complete ({format_time(elapsed)})")
    print(f"  Detected language: {detected_language}")

    # Step 4: Align for better timestamps
    if result.get('segments'):
        try:
            print_step(4, total_steps, "Aligning transcription")
            monitor = ProgressMonitor("Aligning timestamps")
            monitor.start()
            model_a, metadata = whisperx.load_align_model(
                language_code=detected_language,
                device=device
            )
            result = whisperx.align(
                result["segments"],
                model_a,
                metadata,
                audio,
                device,
                return_char_alignments=False
            )
            elapsed = monitor.stop()
            print(f"  ✓ Alignment complete ({format_time(elapsed)})")
        except Exception as e:
            if 'monitor' in locals():
                monitor.stop()
            print(f"  ⚠ Alignment failed: {e}")

    # Step 5: Perform diarization
    diarization_performed = False
    if enable_diarization and hf_token:
        try:
            step_num = 5 if total_steps == 5 else 5
            print_step(step_num, total_steps, "Speaker diarization")

            # Load diarization model
            monitor = ProgressMonitor("Loading diarization model")
            monitor.start()
            from whisperx.diarize import DiarizationPipeline
            diarize_model = DiarizationPipeline(
                use_auth_token=hf_token,
                device=device
            )
            elapsed = monitor.stop()
            print(f"  ✓ Diarization model loaded ({format_time(elapsed)})")

            # Run diarization (this is the slow part)
            print(f"  Running speaker diarization (this may take a while)...")
            monitor = ProgressMonitor("Diarizing speakers")
            monitor.start()
            diarization_result = diarize_model(audio)
            elapsed = monitor.stop()
            print(f"  ✓ Speaker diarization complete ({format_time(elapsed)})")

            # Assign speakers to segments
            monitor = ProgressMonitor("Assigning speakers to segments")
            monitor.start()
            result = whisperx.assign_word_speakers(diarization_result, result)
            elapsed = monitor.stop()
            diarization_performed = True
            print(f"  ✓ Speaker assignment complete ({format_time(elapsed)})")

        except Exception as e:
            if 'monitor' in locals():
                monitor.stop()
            print(f"  ⚠ Diarization failed: {e}")
            import traceback
            traceback.print_exc()
            print("  Continuing without diarization...")
    elif enable_diarization and not hf_token:
        print("\n⚠ HF_TOKEN not provided. Skipping diarization.")

    # Process segments
    segments_list = []
    full_text_parts = []
    speakers_set = set()

    if 'segments' in result:
        for segment in result['segments']:
            segment_dict = {
                'start': segment.get('start'),
                'end': segment.get('end'),
                'text': segment.get('text', '').strip()
            }

            # Add speaker information if available
            if 'speaker' in segment:
                speaker = segment['speaker']
                segment_dict['speaker'] = speaker
                speakers_set.add(speaker)
                full_text_parts.append(f"[{speaker}] {segment_dict['text']}")
            else:
                full_text_parts.append(segment_dict['text'])

            segments_list.append(segment_dict)

    # Build full text
    full_text = ' '.join(full_text_parts) if full_text_parts else result.get('text', '')

    # Calculate execution time
    execution_time = time.time() - start_time

    # Prepare output structure
    output_data = {
        'input_file': str(Path(input_path).name),
        'transcriber': 'WhisperX',
        'model_size': model_size,
        'language': detected_language,
        'execution_time': execution_time,
        'diarization_enabled': diarization_performed,
        'num_speakers': len(speakers_set) if speakers_set else None,
        'speakers': sorted(list(speakers_set)) if speakers_set else [],
        'full_text': full_text.strip(),
        'segments': segments_list,
        'metadata': {
            'device': device,
            'compute_type': compute_type,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
    }

    # Step 6: Save results
    final_step = total_steps if enable_diarization and hf_token else total_steps
    print_step(final_step, total_steps, "Saving results")

    if output_path:
        monitor = ProgressMonitor("Writing JSON file")
        monitor.start()
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        elapsed = monitor.stop()
        print(f"  ✓ Results saved to: {output_path}")
        print(f"  ({format_time(elapsed)})")

    # Print summary
    print(f"\n{'='*70}")
    print("✓ TRANSCRIPTION COMPLETE")
    print(f"{'='*70}")
    print(f"Total execution time: {format_time(execution_time)}")
    print(f"Language: {detected_language}")
    print(f"Segments: {len(segments_list)}")
    print(f"Total text length: {len(full_text)} characters")
    if diarization_performed:
        print(f"Speakers detected: {len(speakers_set)} - {', '.join(sorted(speakers_set))}")
    print(f"{'='*70}\n")

    return output_data


def main():
    parser = argparse.ArgumentParser(
        description='Process video/audio with WhisperX and export to JSON',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python whisperx_processor.py video.mp4

  # Specify output file
  python whisperx_processor.py video.mp4 --output transcript.json

  # Use larger model with language hint
  python whisperx_processor.py video.mp4 --model medium --language en

  # Disable diarization
  python whisperx_processor.py video.mp4 --no-diarization

  # Use parallel mode for faster processing (splits into chunks)
  python whisperx_processor.py video.mp4 --parallel
        """
    )

    parser.add_argument(
        'input',
        help='Input video or audio file'
    )
    parser.add_argument(
        '-o', '--output',
        help='Output JSON file (default: <input_name>_whisperx.json)'
    )
    parser.add_argument(
        '-m', '--model',
        default='base',
        choices=['tiny', 'base', 'small', 'medium', 'large'],
        help='Whisper model size (default: base)'
    )
    parser.add_argument(
        '-l', '--language',
        help='Language code (e.g., en, es, fr). Auto-detect if not specified.'
    )
    parser.add_argument(
        '--no-diarization',
        action='store_true',
        help='Disable speaker diarization'
    )
    parser.add_argument(
        '--hf-token',
        help='HuggingFace token for diarization (or set HF_TOKEN env var)'
    )
    parser.add_argument(
        '--parallel',
        action='store_true',
        help='Use parallel processing mode (splits video into chunks for faster transcription)'
    )
    parser.add_argument(
        '--chunk-duration',
        type=int,
        default=600,
        help='Chunk duration in seconds for parallel mode (default: 600 = 10 minutes)'
    )
    parser.add_argument(
        '--max-workers',
        type=int,
        help='Maximum parallel workers (default: CPU count)'
    )

    args = parser.parse_args()

    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Generate output path if not specified
    if not args.output:
        input_path = Path(args.input)

        if args.parallel:
            # Parallel outputs go to output/parallelization/
            output_dir = Path(__file__).parent / "output" / "parallelization"
            output_dir.mkdir(parents=True, exist_ok=True)
            args.output = str(output_dir / f"{input_path.stem}_parallel.json")
        else:
            # Single-pass outputs go to output/no_parallelization/
            output_dir = Path(__file__).parent / "output" / "no_parallelization"
            output_dir.mkdir(parents=True, exist_ok=True)
            args.output = str(output_dir / f"{input_path.stem}_whisperx.json")

    # Process the file
    try:
        if args.parallel:
            # Use parallel processing mode
            from parallel_transcriber import process_video_parallel
            process_video_parallel(
                input_path=args.input,
                output_path=args.output,
                model_size=args.model,
                language=args.language,
                chunk_duration=args.chunk_duration,
                max_workers=args.max_workers,
                enable_diarization=not args.no_diarization,
                hf_token=args.hf_token
            )
        else:
            # Use standard single-threaded processing
            process_video(
                input_path=args.input,
                output_path=args.output,
                model_size=args.model,
                language=args.language,
                enable_diarization=not args.no_diarization,
                hf_token=args.hf_token
            )
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
