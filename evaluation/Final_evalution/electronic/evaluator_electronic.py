import json
import os
import sys
import time
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from openai import OpenAI

import argparse


gpt_key = os.getenv("OPEN_API_KEY")
client = OpenAI(api_key=gpt_key, base_url="https://api.openai.com/v1")

def compare_humor(caption_a: str, caption_b: str, context: str = "", max_retries: int = 3) -> Optional[str]:


    system_prompt = """You are an impartial humor judge. Given a cartoon description and two candidate captions, decide which caption is more humorous.

Evaluation criteria (reason silently; do not reveal reasoning):
- Relevance: The caption aligns closely with the cartoon description (characters, setting, actions).
- Key conflict scripts: Identify the central incongruity or script opposition implied by the description (e.g., expectation vs reality, authority vs chaos, human vs nonhuman roles) and prefer captions that directly leverage and heighten this conflict.
- Unexpected imagination: Surprise, twist, or creative leap that remains coherent with the scene.
- Wit and wordplay: Puns, double meanings, or clever phrasing that enhance the joke without obscuring it.
- Clarity and punch: Concise, readable, punchy.

Output format:
Respond with exactly one token: A or B. No explanations, no spaces, no punctuation, no newline."""

    user_prompt = f"""Cartoon description: {context}
Caption A: {caption_a}
Caption B: {caption_b}"""


    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model = 'gpt-5-chat-latest',
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=1, 
                temperature=0  
            )
            
            result = response.choices[0].message.content.strip().upper()
            print(result)
            if result in ["A", "B"]:
                return result
            else:
                print(f"Warning: Invalid response '{result}', retrying... (attempt {attempt + 1})")
                continue
                
        except Exception as e:
            print(f"API error on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            continue
    
    print(f"Failed to get valid response after {max_retries} attempts")
    return None

def evaluate_caption_pairs(caption_pairs_data: Dict, context_info: Dict = None, output_file: str = None) -> Dict:

    
    # Initialize result structure with same format as input
    result_data = {
        "contest_number": caption_pairs_data.get("contest_number", "unknown"),
        "description": caption_pairs_data.get("description", "")
    }
    
    contest_number = result_data["contest_number"]
    description = result_data["description"]
    
    # Count total pairs
    group_names = ["group A", "group B"]
    total_pairs = 0
    for group_name in group_names:
        if group_name in caption_pairs_data:
            group_data = caption_pairs_data[group_name]
            if isinstance(group_data, dict):
                total_pairs += sum(len(gt_pairs) for gt_pairs in group_data.values())
            else:
                total_pairs += len(group_data)
    
    print(f"Starting evaluation of {total_pairs} caption pairs for contest {contest_number}...")
    print("=" * 60)
    
    pair_counter = 0
    
    # Process each group
    for group_name in group_names:
        if group_name not in caption_pairs_data:
            print(f"Warning: Group {group_name} not found in data")
            result_data[group_name] = {}
            continue
        
        group_data = caption_pairs_data[group_name]
        print(f"\nProcessing Group {group_name}")
        print("-" * 40)

        result_data[group_name] = {}
        

        for gt_key, gt_pairs in group_data.items():
            print(f"\n  Processing {gt_key}: {len(gt_pairs)} pairs")
            

            result_data[group_name][gt_key] = []
            

            for caption_idx, pair in enumerate(gt_pairs, 1):
                pair_counter += 1
                
                caption_a = pair["caption_a"]
                caption_b = pair["caption_b"]
                
                choice = compare_humor(caption_a, caption_b, description)
                
                if choice:
                    print(f"    Result: Caption {choice} is more humorous")
                else:
                    print(f"    Result: Error - no valid response")
                    choice = None
                

                pair_result = {
                    "caption_a": caption_a,
                    "caption_b": caption_b,
                    "result": choice
                }
                result_data[group_name][gt_key].append(pair_result)
                
                # Save intermediate results every 5 evaluations
                if output_file and pair_counter % 5 == 0:
                    save_results(result_data, output_file + ".tmp")
                    print(f"    Saved intermediate results to {output_file}.tmp")
                
                print()
                

                time.sleep(0.5)
    

    
    return result_data

def save_results(results_data: Dict, output_file: str):
    
    # Create output directory if needed
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    

    metadata = {
        "evaluation_timestamp": datetime.now().isoformat(),
        "contest_number": results_data.get("contest_number", "unknown"),
        "model": "gpt-5"
    }
    

    output_data = {
        "metadata": metadata,
        "results": results_data
    }
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Results saved to: {output_file}")
        return True
        
    except Exception as e:
        print(f"❌ Error saving results: {e}")
        return False


def load_contest_data(contest_number: int, gpt_candidate_file: str, gt_file: str, description_file: str = None) -> Dict:
    
    try:
        # Load candidate captions
        with open(gpt_candidate_file, 'r', encoding='utf-8') as f:
            gpt4o_data = json.load(f)
        

        with open(gt_file, 'r', encoding='utf-8') as f:
            gt_data = json.load(f)
        

        contest_description = ""
        if description_file:
            try:
                with open(description_file, 'r', encoding='utf-8') as f:
                    description_data = json.load(f)
                
                for item in description_data:
                    if item.get("contest_number") == contest_number:
                        contest_description = item.get("description", "")
                        break
            except Exception as e:
                print(f"Warning: Could not load description file: {e}")
        
        print(f"Contest {contest_number} description: {contest_description[:100]}..." if contest_description else "No description loaded")
        
        contest_gpt4o = next((item for item in gpt4o_data if item.get("contest_number") == contest_number), None)
        contest_gt = next((item for item in gt_data if item.get("contest_number") == contest_number), None)
        
        if not contest_gpt4o:
            print(f"Warning: Contest {contest_number} not found in GPT-4o data, skipping")
            return {}
        if not contest_gt:
            print(f"Warning: Contest {contest_number} not found in GT data, skipping")
            return {}
        
        gpt4o_captions = contest_gpt4o.get("captions", [])
        if len(gpt4o_captions) != 5:
            print(f"Warning: Contest {contest_number} has {len(gpt4o_captions)} GPT-4o captions, expected 5")
        
        print(f"Contest {contest_number} - GPT-4o captions: {len(gpt4o_captions)}")
        
        result = {"contest_number": contest_number, "description": contest_description}
        group_names = ["group A", "group B"]
        
        for group_name in group_names:
            if group_name in contest_gt and contest_gt[group_name]:
                gt_captions = contest_gt[group_name]
                print(f"  Group {group_name}: {len(gt_captions)} GT captions")
                
                group_data = {}
                for gt_idx, gt_caption in enumerate(gt_captions):
                    gt_key = f"gt_caption{gt_idx + 1}"
                    print(f"    {gt_key}: {gt_caption}")
                    
                    gt_pairs = []
                    for gpt4o_caption in gpt4o_captions:
                        gt_pairs.append({
                            "caption_a": gpt4o_caption,
                            "caption_b": gt_caption
                        })
                    
                    group_data[gt_key] = gt_pairs
                    print(f"      Created {len(gt_pairs)} pairs for {gt_key}")
                
                result[group_name] = group_data
                total_group_pairs = sum(len(pairs) for pairs in group_data.values())
                print(f"    Total pairs for group {group_name}: {total_group_pairs}")
        
        return result
        
    except Exception as e:
        print(f"Error loading caption data: {e}")
        return {}


def update_aggregated_file(contest_result: Dict, agg_path: str):

    # Load existing aggregated data if present
    if os.path.exists(agg_path):
        try:
            with open(agg_path, "r", encoding="utf-8") as f:
                aggregated = json.load(f)
        except Exception:
            aggregated = []
    else:
        aggregated = []

    # Append the contest result to the list
    aggregated.append(contest_result)

    # Save back
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(aggregated, f, indent=2, ensure_ascii=False)

    print(f"✅ Aggregated results updated -> {agg_path}")


def main():


    print("=" * 80)
    print("GPT-4O HUMOR EVALUATION: Multiple Contests")
    print("=" * 80)

    parser = argparse.ArgumentParser(description="Electronic sheep evaluation")
    parser.add_argument("gpt4o_file", help="Path to GPT-4o candidate file")
    parser.add_argument("out_file", help="Output filename for aggregated results")
    args = parser.parse_args()

    reference_file = "evalute_data/electronic_sheep/sampled3_evaluate_data.json"
    gpt4o_file = args.gpt4o_file
    gt_file = "evalute_data/electronic_sheep/sampled3_evaluate_data.json"
    description_file = "evalute_data/electronic_sheep/merged_description.json"  #give the description of the contest

    with open(reference_file, "r", encoding="utf-8") as f:
        ref_data = json.load(f)

    contest_ids = [item.get("contest_number") for item in ref_data if item.get("contest_number")]

    print(f"Found {len(contest_ids)} contests in GPT-4o data")

    out_dir = "Final_evalution/comparison_results/CLoT"
    os.makedirs(out_dir, exist_ok=True)

    aggregated_path = os.path.join(out_dir, args.out_file)

    for idx in contest_ids:
        print("\n" + "-" * 80)
        print(f"Processing contest {idx}")

        contest_data = load_contest_data(idx, gpt4o_file, gt_file, description_file)
        print(len(contest_data))
        if not contest_data:
            continue

        # Evaluate
        results_data = evaluate_caption_pairs(contest_data)

        # Update aggregate file
        update_aggregated_file(results_data, aggregated_path)



if __name__ == "__main__":
    main()
