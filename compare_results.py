"""
Compare results from different evaluations to demonstrate the generalization problem.
"""
import json
import argparse
from pathlib import Path
from typing import Dict, List
import pandas as pd


def load_results(results_dir: str) -> Dict[str, dict]:
    """Load all result JSON files from directory."""
    results_dir = Path(results_dir)
    results = {}

    for json_file in results_dir.glob('*.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
            results[json_file.stem] = data

    return results


def create_comparison_table(results: Dict[str, dict]) -> pd.DataFrame:
    """Create a comparison table from results."""
    rows = []

    for name, data in results.items():
        # Extract model type and dataset
        if 'multiclass' in name or '6class' in name:
            model_type = '6-Class'
        elif 'binary' in name:
            model_type = 'Binary'
        else:
            model_type = 'Unknown'

        dataset_type = data.get('dataset_type', 'unknown').upper()

        # Get metrics
        if 'binary_metrics' in data:
            accuracy = data['binary_metrics']['accuracy'] * 100
            precision = data['binary_metrics'].get('precision', 0) * 100
            recall = data['binary_metrics'].get('recall', 0) * 100
            f1 = data['binary_metrics'].get('f1', 0) * 100
        else:
            accuracy = data['multiclass_metrics']['accuracy'] * 100
            precision = data['multiclass_metrics'].get('precision', 0) * 100
            recall = data['multiclass_metrics'].get('recall', 0) * 100
            f1 = data['multiclass_metrics'].get('f1', 0) * 100

        rows.append({
            'Model': model_type,
            'Test Set': dataset_type,
            'Accuracy (%)': f'{accuracy:.2f}',
            'Precision (%)': f'{precision:.2f}',
            'Recall (%)': f'{recall:.2f}',
            'F1-Score (%)': f'{f1:.2f}',
        })

    return pd.DataFrame(rows)


def print_comparison(df: pd.DataFrame):
    """Print formatted comparison table."""
    print("\n" + "="*90)
    print("DEEPFAKE DETECTION: GENERALIZATION COMPARISON")
    print("="*90)
    print("\nThis table demonstrates the overfitting problem:")
    print("  - Models trained on FF++ perform well on FF++ (intra-dataset)")
    print("  - Same models FAIL on Celeb-DF (cross-dataset)")
    print("  - Binary model with augmentation shows improved generalization")
    print("\n" + "-"*90)
    print(df.to_string(index=False))
    print("-"*90)

    # Analysis
    print("\nKEY FINDINGS:")

    # Find FF++ and Celeb-DF results for 6-class model
    multiclass_ff = df[(df['Model'] == '6-Class') & (df['Test Set'] == 'FF++')]
    multiclass_celeb = df[(df['Model'] == '6-Class') & (df['Test Set'] == 'CELEBDF')]

    if not multiclass_ff.empty and not multiclass_celeb.empty:
        ff_acc = float(multiclass_ff.iloc[0]['Accuracy (%)'])
        celeb_acc = float(multiclass_celeb.iloc[0]['Accuracy (%)'])
        drop = ff_acc - celeb_acc

        print(f"\n1. 6-Class Model Performance:")
        print(f"   - FF++ (Seen):        {ff_acc:.2f}% ✓ High accuracy")
        print(f"   - Celeb-DF (Unseen):  {celeb_acc:.2f}% ✗ Poor generalization")
        print(f"   - Performance drop:   {drop:.2f}% ⚠ CRITICAL FAILURE")

        if ff_acc > 85 and celeb_acc < 65:
            print(f"\n   → This PROVES the overfitting hypothesis!")
            print(f"   → The model learned FF++-specific artifacts, not general 'fakeness'")

    # Check binary model if available
    binary_celeb = df[(df['Model'] == 'Binary') & (df['Test Set'] == 'CELEBDF')]
    if not binary_celeb.empty:
        binary_acc = float(binary_celeb.iloc[0]['Accuracy (%)'])
        print(f"\n2. Binary Model with Augmentation:")
        print(f"   - Celeb-DF (Unseen):  {binary_acc:.2f}%")

        if not multiclass_celeb.empty:
            improvement = binary_acc - celeb_acc
            print(f"   - Improvement:        +{improvement:.2f}%")

            if improvement > 15:
                print(f"\n   → Aggressive augmentation SIGNIFICANTLY improves generalization!")
                print(f"   → Binary framing + augmentation forces learning general features")

    print("\n" + "="*90 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Compare evaluation results')
    parser.add_argument('--results_dir', type=str, default='results/metrics',
                        help='Directory containing result JSON files')
    parser.add_argument('--output', type=str, default='results/comparison.csv',
                        help='Path to save comparison CSV')
    args = parser.parse_args()

    # Load results
    print(f"Loading results from: {args.results_dir}")
    results = load_results(args.results_dir)

    if not results:
        print(f"No result files found in {args.results_dir}")
        print("Please run evaluations first:")
        print("  1. python evaluate.py --checkpoint results/checkpoints/multiclass_best.pth \\")
        print("                         --test_dir data/faceforensics/val \\")
        print("                         --dataset_type ff++ --binary_eval")
        print("  2. python evaluate.py --checkpoint results/checkpoints/multiclass_best.pth \\")
        print("                         --test_dir data/celebdf/test \\")
        print("                         --dataset_type celebdf --num_classes 6")
        return

    print(f"Found {len(results)} result file(s)")

    # Create comparison table
    df = create_comparison_table(results)

    # Print comparison
    print_comparison(df)

    # Save to CSV
    df.to_csv(args.output, index=False)
    print(f"Comparison saved to: {args.output}")


if __name__ == '__main__':
    main()
