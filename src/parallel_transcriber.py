#!/usr/bin/env python
"""
Parallel video transcription processor.
Splits videos into chunks and transcribes them in parallel for faster processing.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import tempfile
import shutil


def get_video_duration(video_path: str) -> float:
    """Get duration of video file in seconds using ffprobe."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries',
             'format=duration', '-of',
             'default=noprint_wrappers=1:nokey=1', video_path],
            capture_output=True, text=True, timeout=10
        )
        return float(result.stdout.strip())
    except Exception as e:
        raise RuntimeError(f"Failed to get video duration: {e}")


def split_video_into_chunks(
    video_path: str,
    chunk_duration: int = 600,  # 10 minutes in seconds
    output_dir: Optional[str] = None
) -> List[Tuple[str, float, float]]:
    """
    Split a video into chunks of specified duration.

    Args:
        video_path: Path to input video file
        chunk_duration: Duration of each chunk in seconds (default: 600 = 10 minutes)
        output_dir: Directory to save chunks (default: temp directory)

    Returns:
        List of tuples: (chunk_path, start_time, end_time)
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Get total duration
    total_duration = get_video_duration(str(video_path))
    print(f"Video duration: {total_duration:.2f} seconds ({total_duration/60:.1f} minutes)")

    # Create output directory
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="video_chunks_")
    else:
        os.makedirs(output_dir, exist_ok=True)

    chunks = []
    num_chunks = int(total_duration / chunk_duration) + (1 if total_duration % chunk_duration > 0 else 0)

    print(f"Splitting video into {num_chunks} chunks of ~{chunk_duration/60:.1f} minutes each...")

    for i in range(num_chunks):
        start_time = i * chunk_duration
        end_time = min((i + 1) * chunk_duration, total_duration)
        duration = end_time - start_time

        # Create chunk filename
        chunk_path = os.path.join(output_dir, f"chunk_{i:03d}.mp4")

        # Use ffmpeg to extract chunk
        # -ss before -i for faster seeking
        # -c copy for fast processing without re-encoding
        cmd = [
            'ffmpeg',
            '-ss', str(start_time),
            '-i', str(video_path),
            '-t', str(duration),
            '-c', 'copy',
            '-avoid_negative_ts', 'make_zero',
            '-y',  # Overwrite output files
            chunk_path
        ]

        print(f"  Creating chunk {i+1}/{num_chunks}: {start_time:.1f}s - {end_time:.1f}s", end='', flush=True)

        try:
            subprocess.run(
                cmd,
                capture_output=True,
                check=True,
                timeout=300  # 5 minute timeout per chunk
            )
            chunks.append((chunk_path, start_time, end_time))
            print(" ✓")
        except subprocess.CalledProcessError as e:
            print(f" ✗ Failed: {e.stderr.decode()}")
            raise
        except subprocess.TimeoutExpired:
            print(" ✗ Timeout")
            raise

    return chunks


def transcribe_chunk(args: Tuple) -> Dict:
    """
    Transcribe a single video chunk.
    This function will be called in parallel processes.

    Args:
        args: Tuple of (chunk_path, start_offset, chunk_index, model_size, language, enable_diarization, hf_token)

    Returns:
        Dictionary with transcription results
    """
    chunk_path, start_offset, chunk_index, model_size, language, enable_diarization, hf_token = args

    try:
        # Import here to avoid issues with multiprocessing
        import whisperx
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"

        print(f"  [Chunk {chunk_index}] Loading model...")
        model = whisperx.load_model(model_size, device, compute_type=compute_type)

        print(f"  [Chunk {chunk_index}] Loading audio...")
        audio = whisperx.load_audio(chunk_path)

        print(f"  [Chunk {chunk_index}] Transcribing...")
        result = model.transcribe(audio, batch_size=16, language=language)

        detected_language = result.get('language', language or 'unknown')

        # Align timestamps
        if result.get('segments'):
            try:
                print(f"  [Chunk {chunk_index}] Aligning timestamps...")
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
            except Exception as e:
                print(f"  [Chunk {chunk_index}] Alignment failed: {e}")

        # Diarization (optional, can be slow)
        diarization_performed = False
        if enable_diarization and hf_token:
            try:
                print(f"  [Chunk {chunk_index}] Performing diarization...")
                from whisperx.diarize import DiarizationPipeline
                diarize_model = DiarizationPipeline(
                    use_auth_token=hf_token,
                    device=device
                )
                diarization_result = diarize_model(audio)
                result = whisperx.assign_word_speakers(diarization_result, result)
                diarization_performed = True
                print(f"  [Chunk {chunk_index}] Diarization complete")
            except Exception as e:
                print(f"  [Chunk {chunk_index}] Diarization failed: {e}")

        # Adjust timestamps to account for chunk offset
        segments_list = []
        if 'segments' in result:
            for segment in result['segments']:
                segment_dict = {
                    'start': segment.get('start', 0) + start_offset,
                    'end': segment.get('end', 0) + start_offset,
                    'text': segment.get('text', '').strip()
                }
                if 'speaker' in segment:
                    segment_dict['speaker'] = segment['speaker']
                segments_list.append(segment_dict)

        print(f"  [Chunk {chunk_index}] ✓ Complete ({len(segments_list)} segments)")

        return {
            'chunk_index': chunk_index,
            'start_offset': start_offset,
            'language': detected_language,
            'diarization_performed': diarization_performed,
            'segments': segments_list,
            'success': True
        }

    except Exception as e:
        print(f"  [Chunk {chunk_index}] ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return {
            'chunk_index': chunk_index,
            'start_offset': start_offset,
            'error': str(e),
            'success': False
        }


def merge_chunk_results(chunk_results: List[Dict], input_file: str, model_size: str, execution_time: float) -> Dict:
    """
    Merge results from multiple chunks into a single transcription output.

    Args:
        chunk_results: List of transcription results from each chunk
        input_file: Original input filename
        model_size: Whisper model size used
        execution_time: Total execution time

    Returns:
        Combined transcription result dictionary
    """
    # Sort by chunk index
    chunk_results = sorted([r for r in chunk_results if r.get('success')], key=lambda x: x['chunk_index'])

    if not chunk_results:
        raise ValueError("No successful chunk transcriptions to merge")

    # Merge all segments
    all_segments = []
    speakers_set = set()
    full_text_parts = []

    for chunk_result in chunk_results:
        for segment in chunk_result.get('segments', []):
            all_segments.append(segment)

            if 'speaker' in segment:
                speaker = segment['speaker']
                speakers_set.add(speaker)
                full_text_parts.append(f"[{speaker}] {segment['text']}")
            else:
                full_text_parts.append(segment['text'])

    # Build full text
    full_text = ' '.join(full_text_parts)

    # Check if any chunk performed diarization
    diarization_performed = any(r.get('diarization_performed', False) for r in chunk_results)

    # Get language (should be same across all chunks)
    language = chunk_results[0].get('language', 'unknown')

    # Build output structure
    output_data = {
        'input_file': Path(input_file).name,
        'transcriber': 'WhisperX (Parallel)',
        'model_size': model_size,
        'language': language,
        'execution_time': execution_time,
        'num_chunks': len(chunk_results),
        'diarization_enabled': diarization_performed,
        'num_speakers': len(speakers_set) if speakers_set else None,
        'speakers': sorted(list(speakers_set)) if speakers_set else [],
        'full_text': full_text.strip(),
        'segments': all_segments,
        'metadata': {
            'processing_mode': 'parallel',
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
    }

    return output_data


def process_video_parallel(
    input_path: str,
    output_path: Optional[str] = None,
    model_size: str = "base",
    language: Optional[str] = None,
    chunk_duration: int = 600,  # 10 minutes
    max_workers: Optional[int] = None,
    enable_diarization: bool = False,  # Disabled by default for parallel (slower)
    hf_token: Optional[str] = None,
    keep_chunks: bool = False
) -> Dict:
    """
    Process a video with parallel chunk transcription.

    Args:
        input_path: Path to input video file
        output_path: Optional path to save JSON output
        model_size: Whisper model size
        language: Optional language code
        chunk_duration: Duration of each chunk in seconds (default: 600 = 10 min)
        max_workers: Maximum parallel workers (default: CPU count)
        enable_diarization: Whether to enable speaker diarization (slower)
        hf_token: HuggingFace token for diarization
        keep_chunks: Keep chunk files after processing

    Returns:
        Dictionary containing merged transcription results
    """
    start_time = time.time()

    print(f"\n{'='*70}")
    print(f"PARALLEL TRANSCRIPTION MODE")
    print(f"{'='*70}")
    print(f"Input: {input_path}")
    print(f"Model: {model_size}")
    print(f"Chunk duration: {chunk_duration//60} minutes")
    print(f"Max workers: {max_workers or 'auto'}")
    print(f"{'='*70}\n")

    # Step 1: Split video into chunks
    print("[1/3] Splitting video into chunks...")
    chunk_dir = tempfile.mkdtemp(prefix="video_chunks_")
    try:
        chunks = split_video_into_chunks(input_path, chunk_duration, chunk_dir)
        print(f"✓ Created {len(chunks)} chunks\n")

        # Step 2: Transcribe chunks in parallel
        print(f"[2/3] Transcribing chunks in parallel ({max_workers or 'auto'} workers)...")

        # Get HF token
        hf_token = hf_token or os.getenv("HF_TOKEN")

        # Prepare arguments for each chunk
        chunk_args = [
            (chunk_path, start_time, idx, model_size, language, enable_diarization, hf_token)
            for idx, (chunk_path, start_time, end_time) in enumerate(chunks)
        ]

        # Process chunks in parallel
        chunk_results = []
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(transcribe_chunk, args): args for args in chunk_args}

            for future in as_completed(futures):
                try:
                    result = future.result()
                    chunk_results.append(result)
                except Exception as e:
                    print(f"Chunk processing failed: {e}")

        print(f"\n✓ Transcribed {len(chunk_results)} chunks\n")

        # Step 3: Merge results
        print("[3/3] Merging chunk results...")
        execution_time = time.time() - start_time
        output_data = merge_chunk_results(chunk_results, input_path, model_size, execution_time)
        print("✓ Results merged\n")

        # Save output
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"✓ Results saved to: {output_path}\n")

        # Print summary
        print(f"{'='*70}")
        print("✓ PARALLEL TRANSCRIPTION COMPLETE")
        print(f"{'='*70}")
        print(f"Total execution time: {execution_time:.2f}s ({execution_time/60:.1f} minutes)")
        print(f"Language: {output_data['language']}")
        print(f"Chunks processed: {output_data['num_chunks']}")
        print(f"Total segments: {len(output_data['segments'])}")
        print(f"Total text length: {len(output_data['full_text'])} characters")
        if output_data.get('speakers'):
            print(f"Speakers detected: {output_data['num_speakers']} - {', '.join(output_data['speakers'])}")
        print(f"{'='*70}\n")

        return output_data

    finally:
        # Cleanup chunk files unless requested to keep
        if not keep_chunks and os.path.exists(chunk_dir):
            print(f"Cleaning up chunk files from {chunk_dir}...")
            shutil.rmtree(chunk_dir)
            print("✓ Cleanup complete\n")


def main():
    parser = argparse.ArgumentParser(
        description='Process video with parallel chunk transcription for faster processing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage - split into 10-minute chunks (default)
  python parallel_transcriber.py video.mp4

  # Split into specific number of chunks (easy way)
  python parallel_transcriber.py video.mp4 --chunks 12

  # Use specific chunk duration (precise way)
  python parallel_transcriber.py video.mp4 --chunk-duration 480

  # Specify output and model
  python parallel_transcriber.py video.mp4 -o output.json --model medium

  # Limit to 4 parallel workers
  python parallel_transcriber.py video.mp4 --max-workers 4

  # Enable diarization (slower but identifies speakers)
  python parallel_transcriber.py video.mp4 --chunks 12 --diarization --hf-token YOUR_TOKEN
        """
    )

    parser.add_argument('input', help='Input video or audio file')
    parser.add_argument('-o', '--output', help='Output JSON file (default: <input>_parallel.json)')
    parser.add_argument('-m', '--model', default='base',
                       choices=['tiny', 'base', 'small', 'medium', 'large'],
                       help='Whisper model size (default: base)')
    parser.add_argument('-l', '--language', help='Language code (e.g., en, es, fr)')

    # Chunk specification - mutually exclusive
    chunk_group = parser.add_mutually_exclusive_group()
    chunk_group.add_argument('--chunks', type=int,
                            help='Number of chunks to split video into (e.g., 12, 16)')
    chunk_group.add_argument('--chunk-duration', type=int, default=600,
                            help='Chunk duration in seconds (default: 600 = 10 minutes)')

    parser.add_argument('--max-workers', type=int,
                       help='Maximum parallel workers (default: CPU count)')
    parser.add_argument('--diarization', action='store_true',
                       help='Enable speaker diarization (slower)')
    parser.add_argument('--hf-token', help='HuggingFace token for diarization')
    parser.add_argument('--keep-chunks', action='store_true',
                       help='Keep chunk files after processing')

    args = parser.parse_args()

    # Validate input
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Calculate chunk_duration if --chunks was specified
    chunk_duration = args.chunk_duration
    if args.chunks:
        # Get video duration to calculate chunk duration
        try:
            video_duration = get_video_duration(args.input)
            chunk_duration = int(video_duration / args.chunks)
            print(f"Splitting into {args.chunks} chunks of ~{chunk_duration} seconds ({chunk_duration/60:.1f} minutes) each")
        except Exception as e:
            print(f"Error: Could not determine video duration: {e}")
            sys.exit(1)

    # Generate output path if not specified
    if not args.output:
        input_path = Path(args.input)
        # Parallel outputs go to output/parallelization/
        output_dir = Path(__file__).parent / "output" / "parallelization"
        output_dir.mkdir(parents=True, exist_ok=True)
        args.output = str(output_dir / f"{input_path.stem}_parallel.json")

    # Process video
    try:
        process_video_parallel(
            input_path=args.input,
            output_path=args.output,
            model_size=args.model,
            language=args.language,
            chunk_duration=chunk_duration,
            max_workers=args.max_workers,
            enable_diarization=args.diarization,
            hf_token=args.hf_token,
            keep_chunks=args.keep_chunks
        )
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
