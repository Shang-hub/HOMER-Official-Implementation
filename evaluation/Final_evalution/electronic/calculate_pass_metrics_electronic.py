
import json
import os


def pass_at_k(num_cand, num_gt, num_correct, k):
    import math
    if num_correct == 0:
        return 0.0
    if num_cand - num_correct < k:
        return 1.0
    res = 1.0
    for i in range(k):
        res *= (num_cand - num_correct - i) / (num_cand - i)
    return 1 - res


def compute_pass_metrics(group_samples):
    n = len(group_samples)  # should be 5
    num_correct = sum(1 for d in group_samples if d['result'] == 'A')
    metrics = {}
    for k in [1, 3, 5]:
        metrics[f'pass@{k}'] = pass_at_k(n, 1, num_correct, k)
    return metrics


def compute_metrics_for_contest(contest_data):
    results = {}
    group_names = ['group A', 'group B']
    
    for group in group_names:
        if group not in contest_data:
            print(f"Warning: Group {group} not found in contest data")
            continue
            
        group_data = contest_data[group]
        
        if isinstance(group_data, dict):
            all_gt_metrics = []
            
            for gt_key, gt_pairs in group_data.items():
                if isinstance(gt_pairs, list) and len(gt_pairs) > 0:
                    gt_metrics = compute_pass_metrics(gt_pairs)
                    all_gt_metrics.append(gt_metrics)
            
            if all_gt_metrics:
                avg_metrics = {}
                for metric in ['pass@1', 'pass@3', 'pass@5']:
                    avg_metrics[metric] = sum(gt_metrics[metric] for gt_metrics in all_gt_metrics) / len(all_gt_metrics)
                
                results[group] = avg_metrics
            else:
                results[group] = {'pass@1': 0.0, 'pass@3': 0.0, 'pass@5': 0.0}
        else:
            group_metrics = compute_pass_metrics(group_data)
            results[group] = group_metrics
    
    return results


def load_aggregated_results(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading aggregated results: {e}")
        return {}


def calculate_overall_averages(all_contest_metrics):
    group_names = ['group A', 'group B']
    overall_averages = {}
    
    for group in group_names:
        group_metrics = []
        
        # Collect metrics for this group from all contests
        for contest_metrics in all_contest_metrics:
            if group in contest_metrics:
                group_metrics.append(contest_metrics[group])
        
        if group_metrics:
            # Calculate average across all contests for this group
            avg_metrics = {}
            for metric in ['pass@1', 'pass@3', 'pass@5']:
                avg_metrics[metric] = sum(contest_metrics[metric] for contest_metrics in group_metrics) / len(group_metrics)
            
            overall_averages[group] = avg_metrics
            print(f"OVERALL AVERAGE {group}: pass@1={avg_metrics['pass@1']:.3f}, pass@3={avg_metrics['pass@3']:.3f}, pass@5={avg_metrics['pass@5']:.3f}")
        else:
            overall_averages[group] = {'pass@1': 0.0, 'pass@3': 0.0, 'pass@5': 0.0}
    
    return overall_averages





def main():
    
    print("=" * 80)
    print("ELECTRONIC SHEEP PASS@K METRICS CALCULATION")
    print("=" * 80)
    
    aggregated_file = "results.json"
    print(f"Loading aggregated results from: {aggregated_file}")
    
    my_data_dict = load_aggregated_results(aggregated_file)
    
    if not my_data_dict:
        print("❌ No data loaded. Exiting.")
        return
    
    # Process each contest (now stored as a list)
    if isinstance(my_data_dict, list):
        contest_list = my_data_dict
    else:
        # Fallback for old dictionary format
        contest_list = [my_data_dict[k] for k in my_data_dict.keys()]
    
    print(f"Found {len(contest_list)} contests")
    
    # Collect all contest metrics for overall average calculation
    all_contest_metrics = []

    for contest_data in contest_list:
        contest_id = contest_data.get("contest_number", "unknown")

        # Compute metrics for this contest
        contest_metrics = compute_metrics_for_contest(contest_data)
        
        # Add to collection for overall average calculation
        all_contest_metrics.append(contest_metrics)
    

    print(f"\n{'='*80}")
    print("CALCULATING OVERALL AVERAGES ACROSS ALL CONTESTS")
    print(f"{'='*80}")
    
    overall_averages = calculate_overall_averages(all_contest_metrics)
    
    # Prepare all contest results for saving
    all_results = {}
    for i, contest_data in enumerate(contest_list):
        contest_id = contest_data.get("contest_number", "unknown")
        contest_metrics = all_contest_metrics[i]
        all_results[str(contest_id)] = {
            "contest_id": contest_id,
            "metrics": contest_metrics
        }
    
    # Add overall averages and aggregated file info
    all_results["overall_averages"] = overall_averages
    all_results["aggregated_file"] = aggregated_file
    
    # Save everything to one file
    output_file = "Final_evalution/results/electronic/passk_results.json"

    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"✅ All results saved to {output_file}")
        print(f"✅ Aggregated file name recorded: {aggregated_file}")
    except Exception as e:
        print(f"❌ Error saving all results: {e}")
    
    print(f"\n✅ Completed processing {len(contest_list)} contests")
    print(f"✅ Overall averages calculated and saved to the same file")
    print(f"✅ Aggregated file name recorded: {aggregated_file}")


if __name__ == "__main__":
    main()