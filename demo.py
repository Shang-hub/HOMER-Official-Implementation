import argparse
import json
import os
from pathlib import Path

from extractor import DescriptionExtractor
from generator import CaptionGenerator
from imaginator import GenDes


def extract_segment(blob, marker):
    token = f"{marker}:"
    if token not in blob:
        return blob.strip()
    remainder = blob.split(token, 1)[1]
    return remainder.strip().split("##", 1)[0].strip()


def run_demo(contest_number, humor_db_path):
    gpt_key = os.environ.get("OPEN_API_KEY")
    if not gpt_key:
        raise EnvironmentError("OPEN_API_KEY environment variable is required.")

    description_agent = DescriptionExtractor(gpt_key=gpt_key)
    imagination_agent = GenDes(gpt_key=gpt_key, humor_db_path=str(humor_db_path))
    caption_agent = CaptionGenerator(gpt_key=gpt_key)

    description_response, _ = description_agent.description_gpt4_o([contest_number])
    conflict_scripts, _ = description_agent.construct_conflict_scripts_gpt4_o(
        [contest_number], description_response
    )

    imagination_material = imagination_agent.summary_imagination_gpt4_o(
        contest_number=[contest_number],
        description=description_response,
        conflict_scripts=conflict_scripts,
    )
   
    chosen_conflict, imagination_path, caption_blob = caption_agent.generate_caption_gpt4_o(
        contest_number=[contest_number],
        description=description_response,
        conflict_scripts=conflict_scripts,
        summary_imagination_response=imagination_material,
    )

    return {
        "contest_number": contest_number,
        "description": description_response,
        "conflict_scripts": conflict_scripts,
        "imagination_material": imagination_material,
        "chosen_conflict_scripts": chosen_conflict,
        "chosen_imagination_path": imagination_path,
        "caption": extract_segment(caption_blob, "##Caption"),
        "explanation": extract_segment(caption_blob, "##Explanation"),
        "raw_caption": caption_blob,
    }


def save_output(payload, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    contest = payload["contest_number"]
    with (output_dir / f"{contest}_result.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the demo pipeline for a single contest.")
    parser.add_argument("--contest", type=int, default=530, help="Contest number to process.")
    parser.add_argument(
        "--humor-db",
        type=Path,
        default=Path("HOMER/data/Our_joke_database/humor_rag_large_database.csv"),
        help="Path to the humor database CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("HOMER/data/output"),
        help="Directory where the demo output JSON will be saved.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    payload = run_demo(args.contest, args.humor_db)
    save_output(payload, args.output_dir)
    print(f"Demo output saved to {args.output_dir / f'{args.contest}_result.json'}")


if __name__ == "__main__":
    main()
