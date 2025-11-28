"""Compare two transcription JSON files."""
import json
import sys
from pathlib import Path


def load_json(filepath):
    """Load JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def calculate_metrics(data):
    """Calculate key metrics from transcription data."""
    metrics = {}

    # Basic info
    if 'segments' in data:
        metrics['num_segments'] = len(data['segments'])

        # Calculate total duration from segments
        if data['segments']:
            metrics['duration'] = data['segments'][-1].get('end', 0)
        else:
            metrics['duration'] = 0

        # Calculate average confidence if available
        confidences = []
        for seg in data['segments']:
            if 'confidence' in seg:
                confidences.append(seg['confidence'])
            # Also check words
            if 'words' in seg:
                for word in seg['words']:
                    if 'confidence' in word:
                        confidences.append(word['confidence'])

        if confidences:
            metrics['avg_confidence'] = sum(confidences) / len(confidences)
            metrics['min_confidence'] = min(confidences)
            metrics['max_confidence'] = max(confidences)
        else:
            metrics['avg_confidence'] = None

        # Count total words
        word_count = 0
        for seg in data['segments']:
            if 'words' in seg:
                word_count += len(seg['words'])
            elif 'text' in seg:
                # Estimate from text
                word_count += len(seg['text'].split())

        metrics['word_count'] = word_count

        # Full text
        metrics['full_text'] = data.get('text', '')
        if not metrics['full_text'] and data['segments']:
            metrics['full_text'] = ' '.join(seg.get('text', '') for seg in data['segments'])

        metrics['char_count'] = len(metrics['full_text'])

        # Calculate words per minute
        if metrics['duration'] > 0:
            metrics['words_per_minute'] = (word_count / metrics['duration']) * 60
        else:
            metrics['words_per_minute'] = 0

    # Language detection
    if 'language' in data:
        metrics['language'] = data['language']

    return metrics


def print_comparison(file1, file2, data1, data2):
    """Print comparison of two transcription files."""
    metrics1 = calculate_metrics(data1)
    metrics2 = calculate_metrics(data2)

    print("\n" + "="*80)
    print("TRANSCRIPTION COMPARISON")
    print("="*80)
    print(f"\nFile 1: {file1}")
    print(f"File 2: {file2}")
    print("\n" + "-"*80)
    print("METRICS COMPARISON")
    print("-"*80)

    # Format comparison table
    metrics_to_compare = [
        ('Duration (seconds)', 'duration'),
        ('Number of segments', 'num_segments'),
        ('Word count', 'word_count'),
        ('Character count', 'char_count'),
        ('Words per minute', 'words_per_minute'),
        ('Average confidence', 'avg_confidence'),
        ('Min confidence', 'min_confidence'),
        ('Max confidence', 'max_confidence'),
        ('Language', 'language'),
    ]

    print(f"\n{'Metric':<30} {'File 1':>20} {'File 2':>20} {'Difference':>20}")
    print("-"*95)

    for label, key in metrics_to_compare:
        val1 = metrics1.get(key)
        val2 = metrics2.get(key)

        if val1 is None or val2 is None:
            diff = 'N/A'
            val1_str = str(val1) if val1 is not None else 'N/A'
            val2_str = str(val2) if val2 is not None else 'N/A'
        elif isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
            diff = val2 - val1
            if isinstance(val1, float):
                val1_str = f"{val1:.2f}"
                val2_str = f"{val2:.2f}"
                diff_str = f"{diff:+.2f}"
            else:
                val1_str = str(val1)
                val2_str = str(val2)
                diff_str = f"{diff:+d}"
        else:
            val1_str = str(val1)
            val2_str = str(val2)
            diff_str = 'N/A'

        print(f"{label:<30} {val1_str:>20} {val2_str:>20} {diff_str:>20}")

    print("\n" + "-"*80)
    print("TEXT PREVIEW (First 500 characters)")
    print("-"*80)
    print(f"\nFile 1:")
    print(metrics1['full_text'][:500])
    print(f"\nFile 2:")
    print(metrics2['full_text'][:500])

    # Text similarity
    text1 = metrics1['full_text'].lower().strip()
    text2 = metrics2['full_text'].lower().strip()

    if text1 == text2:
        print("\n" + "="*80)
        print("RESULT: The transcriptions are IDENTICAL")
        print("="*80)
    else:
        # Simple character-level similarity
        max_len = max(len(text1), len(text2))
        if max_len > 0:
            # Count matching characters at same positions
            matches = sum(c1 == c2 for c1, c2 in zip(text1, text2))
            similarity = (matches / max_len) * 100
            print("\n" + "="*80)
            print(f"Text similarity: {similarity:.2f}% (character-level)")
            print("="*80)

    print()


def main():
    if len(sys.argv) != 3:
        print("Usage: python compare_recordings.py <file1.json> <file2.json>")
        sys.exit(1)

    file1 = sys.argv[1]
    file2 = sys.argv[2]

    if not Path(file1).exists():
        print(f"Error: File not found: {file1}")
        sys.exit(1)

    if not Path(file2).exists():
        print(f"Error: File not found: {file2}")
        sys.exit(1)

    data1 = load_json(file1)
    data2 = load_json(file2)

    print_comparison(file1, file2, data1, data2)


if __name__ == '__main__':
    main()
