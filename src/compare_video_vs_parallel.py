#!/usr/bin/env python3
"""
Compare GMT20251031_recording_video.json (reference) with
GMT20251031-220228_Recording_avo_640x360_parallel_with_diarization(original).json
"""

import json
from typing import Dict, List
from difflib import SequenceMatcher
import re


def load_json(filepath: str) -> dict:
    """Load JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


def calculate_wer(reference: str, hypothesis: str) -> float:
    """Calculate Word Error Rate (WER)."""
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()

    d = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]

    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i-1] == hyp_words[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                substitution = d[i-1][j-1] + 1
                insertion = d[i][j-1] + 1
                deletion = d[i-1][j] + 1
                d[i][j] = min(substitution, insertion, deletion)

    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 100.0

    wer = (d[len(ref_words)][len(hyp_words)] / len(ref_words)) * 100
    return wer


def calculate_similarity(text1: str, text2: str) -> float:
    """Calculate similarity ratio between two texts."""
    normalized1 = normalize_text(text1)
    normalized2 = normalize_text(text2)
    return SequenceMatcher(None, normalized1, normalized2).ratio() * 100


def extract_full_text(data: dict) -> str:
    """Extract full text from transcription data."""
    if 'full_text' in data:
        return data['full_text']
    if 'segments' in data:
        return ' '.join(seg.get('text', '') for seg in data['segments'])
    return ""


def compare_speaker_accuracy(ref_segments: List[Dict], comp_segments: List[Dict]) -> Dict:
    """Compare speaker diarization accuracy."""
    matches = 0
    mismatches = 0
    confusion_matrix = {}
    mismatch_examples = []

    # Match segments by timestamp
    for ref_seg in ref_segments:
        ref_start = ref_seg.get('start', 0)
        ref_speaker = ref_seg.get('speaker', 'Unknown')
        ref_text = ref_seg.get('text', '').strip()

        # Find closest comparison segment
        closest_seg = None
        min_diff = float('inf')

        for comp_seg in comp_segments:
            comp_start = comp_seg.get('start', 0)
            time_diff = abs(ref_start - comp_start)

            if time_diff < min_diff and time_diff < 1.0:  # Within 1 second
                min_diff = time_diff
                closest_seg = comp_seg

        if closest_seg:
            comp_speaker = closest_seg.get('speaker', 'Unknown')

            if ref_speaker == comp_speaker:
                matches += 1
            else:
                mismatches += 1

                # Track confusion matrix
                if ref_speaker not in confusion_matrix:
                    confusion_matrix[ref_speaker] = {}
                if comp_speaker not in confusion_matrix[ref_speaker]:
                    confusion_matrix[ref_speaker][comp_speaker] = 0
                confusion_matrix[ref_speaker][comp_speaker] += 1

                # Collect examples
                if len(mismatch_examples) < 10:
                    mismatch_examples.append({
                        'text': ref_text[:100],
                        'reference_speaker': ref_speaker,
                        'comparison_speaker': comp_speaker,
                        'start': ref_start
                    })

    total = matches + mismatches
    accuracy = (matches / total * 100) if total > 0 else 0

    return {
        'accuracy_percentage': round(accuracy, 2),
        'total_segments_compared': total,
        'speaker_matches': matches,
        'speaker_mismatches': mismatches,
        'confusion_matrix': confusion_matrix,
        'mismatch_examples': mismatch_examples
    }


def compare_segments_by_time(ref_segments: List[Dict], comp_segments: List[Dict]) -> List[Dict]:
    """Compare segments that overlap in time."""
    differences = []

    for ref_seg in ref_segments:
        ref_start = ref_seg.get('start', 0)
        ref_end = ref_seg.get('end', 0)
        ref_text = ref_seg.get('text', '').strip()

        overlapping = []
        for comp_seg in comp_segments:
            comp_start = comp_seg.get('start', 0)
            comp_end = comp_seg.get('end', 0)

            if ref_start <= comp_end and ref_end >= comp_start:
                overlapping.append(comp_seg)

        if overlapping:
            comp_text = ' '.join(seg.get('text', '').strip() for seg in overlapping)
            similarity = calculate_similarity(ref_text, comp_text)

            if similarity < 95:
                differences.append({
                    'time': ref_start,
                    'reference_text': ref_text,
                    'comparison_text': comp_text,
                    'similarity': round(similarity, 2),
                    'ref_speaker': ref_seg.get('speaker', 'Unknown'),
                    'comp_speaker': overlapping[0].get('speaker', 'Unknown') if overlapping else 'Unknown'
                })

    return differences


def main():
    # File paths
    reference_file = "/Users/ronald/Documents/Projects/mp4_transcript_project/output/GMT20251031_recording_video.json"
    comparison_file = "/Users/ronald/Documents/Projects/mp4_transcript_project/output/parallelization/GMT20251031-220228_Recording_avo_640x360_parallel_12chunks.json"

    print("Loading transcription files...")
    print(f"Reference: GMT20251031_recording_video.json")
    print(f"Comparison: GMT20251031-220228_Recording_avo_640x360_parallel_12chunks.json")

    reference_data = load_json(reference_file)
    comparison_data = load_json(comparison_file)

    print("\n" + "="*80)
    print("TRANSCRIPTION COMPARISON: VIDEO vs PARALLEL")
    print("="*80)

    # Basic metadata
    print("\n" + "-"*80)
    print("FILE METADATA")
    print("-"*80)

    ref_segments = reference_data.get('segments', [])
    comp_segments = comparison_data.get('segments', [])

    print(f"\nReference (Video Recording):")
    print(f"  Segments: {len(ref_segments)}")
    print(f"  Duration: {ref_segments[-1].get('end', 0):.2f}s" if ref_segments else "  Duration: N/A")
    print(f"  Speakers: {len(set(s.get('speaker', 'Unknown') for s in ref_segments))}")

    print(f"\nComparison (Parallel with Diarization):")
    print(f"  Segments: {len(comp_segments)}")
    print(f"  Duration: {comp_segments[-1].get('end', 0):.2f}s" if comp_segments else "  Duration: N/A")
    print(f"  Speakers: {len(set(s.get('speaker', 'Unknown') for s in comp_segments))}")
    print(f"  Chunks: {comparison_data.get('num_chunks', 'N/A')}")

    # Extract full texts
    ref_full_text = extract_full_text(reference_data)
    comp_full_text = extract_full_text(comparison_data)

    # Calculate overall WER
    print("\n" + "-"*80)
    print("TRANSCRIPTION ACCURACY METRICS")
    print("-"*80)

    wer = calculate_wer(ref_full_text, comp_full_text)
    similarity = calculate_similarity(ref_full_text, comp_full_text)

    print(f"\nWord Error Rate (WER): {wer:.2f}%")
    print(f"Text Accuracy: {100 - wer:.2f}%")
    print(f"Text Similarity: {similarity:.2f}%")

    if wer > 15:
        assessment = "Poor - High Error Rate"
    elif wer > 10:
        assessment = "Fair - Moderate Error Rate"
    elif wer > 5:
        assessment = "Good - Low Error Rate"
    else:
        assessment = "Excellent - Very Low Error Rate"

    print(f"Assessment: {assessment}")

    # Segment-level comparison
    print("\n" + "-"*80)
    print("SEGMENT-LEVEL ANALYSIS")
    print("-"*80)

    differences = compare_segments_by_time(ref_segments, comp_segments)
    differences.sort(key=lambda x: x['similarity'])

    print(f"\nTotal segments in reference: {len(ref_segments)}")
    print(f"Segments with differences (< 95% similarity): {len(differences)}")
    print(f"Percentage with differences: {len(differences)/len(ref_segments)*100:.1f}%")

    # Show worst differences
    print("\n" + "-"*80)
    print("WORST TRANSCRIPTION DIFFERENCES (Top 10)")
    print("-"*80)

    for i, diff in enumerate(differences[:10], 1):
        print(f"\n{i}. Time: {diff['time']:.2f}s | Similarity: {diff['similarity']:.1f}%")
        print(f"   Ref Speaker: {diff['ref_speaker']}")
        print(f"   Comp Speaker: {diff['comp_speaker']}")
        print(f"   Reference: \"{diff['reference_text'][:120]}\"")
        print(f"   Parallel:  \"{diff['comparison_text'][:120]}\"")

    # Speaker diarization accuracy
    print("\n" + "-"*80)
    print("SPEAKER DIARIZATION ACCURACY")
    print("-"*80)

    speaker_results = compare_speaker_accuracy(ref_segments, comp_segments)

    print(f"\nSpeaker Accuracy: {speaker_results['accuracy_percentage']:.2f}%")
    print(f"Total Segments Compared: {speaker_results['total_segments_compared']}")
    print(f"Speaker Matches: {speaker_results['speaker_matches']}")
    print(f"Speaker Mismatches: {speaker_results['speaker_mismatches']}")

    if speaker_results['accuracy_percentage'] < 50:
        speaker_assessment = "Critical - Very Low Accuracy"
    elif speaker_results['accuracy_percentage'] < 70:
        speaker_assessment = "Poor - Low Accuracy"
    elif speaker_results['accuracy_percentage'] < 85:
        speaker_assessment = "Fair - Moderate Accuracy"
    else:
        speaker_assessment = "Good - High Accuracy"

    print(f"Assessment: {speaker_assessment}")

    # Confusion matrix
    print("\nSpeaker Confusion Matrix (Top Mismatches):")
    for ref_speaker, comp_speakers in sorted(speaker_results['confusion_matrix'].items())[:5]:
        print(f"\n  {ref_speaker}:")
        for comp_speaker, count in sorted(comp_speakers.items(), key=lambda x: -x[1])[:3]:
            print(f"    -> {comp_speaker}: {count} times")

    # Summary
    print("\n" + "="*80)
    print("OVERALL SUMMARY")
    print("="*80)

    print(f"\n1. Transcription Accuracy: {100 - wer:.2f}% ({assessment})")
    print(f"2. Word Error Rate: {wer:.2f}%")
    print(f"3. Text Similarity: {similarity:.2f}%")
    print(f"4. Speaker Accuracy: {speaker_results['accuracy_percentage']:.2f}% ({speaker_assessment})")
    print(f"5. Segments with differences: {len(differences)}/{len(ref_segments)} ({len(differences)/len(ref_segments)*100:.1f}%)")

    print("\n" + "-"*80)
    print("RECOMMENDATION")
    print("-"*80)

    if wer > 15 or speaker_results['accuracy_percentage'] < 50:
        print("\n⚠️  NOT RECOMMENDED FOR PRODUCTION USE")
        print("The parallel processing approach shows significant degradation in both")
        print("transcription and speaker diarization accuracy.")
    elif wer > 10 or speaker_results['accuracy_percentage'] < 70:
        print("\n⚠️  USE WITH CAUTION")
        print("The parallel processing shows moderate accuracy degradation.")
        print("Suitable for draft transcriptions only.")
    else:
        print("\n✓ ACCEPTABLE FOR PRODUCTION USE")
        print("The parallel processing maintains good accuracy levels.")

    # Save results
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"/Users/ronald/Documents/Projects/mp4_transcript_project/comparisons/comparison_report_{timestamp}.json"

    results = {
        'comparison_metadata': {
            'comparison_date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'comparison_type': 'Video Recording vs Parallel Processing (12 chunks)',
            'reference_file': 'GMT20251031_recording_video.json',
            'comparison_file': 'GMT20251031-220228_Recording_avo_640x360_parallel_12chunks.json'
        },
        'accuracy_metrics': {
            'transcription': {
                'word_error_rate': round(wer, 2),
                'text_accuracy': round(100 - wer, 2),
                'text_similarity': round(similarity, 2),
                'assessment': assessment,
                'segments_with_differences': {
                    'count': len(differences),
                    'total': len(ref_segments),
                    'percentage': round(len(differences)/len(ref_segments)*100, 2)
                },
                'worst_differences': differences[:10]
            },
            'speaker_diarization': speaker_results
        },
        'file_metadata': {
            'reference': {
                'segments': len(ref_segments),
                'speakers': len(set(s.get('speaker', 'Unknown') for s in ref_segments)),
                'duration': ref_segments[-1].get('end', 0) if ref_segments else 0
            },
            'comparison': {
                'segments': len(comp_segments),
                'speakers': len(set(s.get('speaker', 'Unknown') for s in comp_segments)),
                'duration': comp_segments[-1].get('end', 0) if comp_segments else 0,
                'num_chunks': comparison_data.get('num_chunks', 'N/A')
            }
        }
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print(f"\nDetailed results saved to: {output_file}")
    print()


if __name__ == "__main__":
    main()
