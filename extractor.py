

import base64
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

CHAT_COMPLETION_URL = "https://api.openai.com/v1/chat/completions"

DEFAULT_IMAGE_ROOT = Path("HOMER/data/datasets/humorbench/cartoons")


@dataclass
class DescriptionExtractor:
   
    def __init__(self, gpt_key = None, max_retries = 5, retry_delay = 2):
        
        self.gpt_key = gpt_key
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.image_root = DEFAULT_IMAGE_ROOT
        self.session = requests.Session()

    def encode_image(self, relative_path):
        path = Path(relative_path)
        if not path.is_absolute():
            path = (self.image_root / path).resolve()
        with open(path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def description_gpt4_o(self, contest_numbers):
        """Generate vivid descriptions for one or more contests."""
        results = {}
        attempts = {}

        for contest_id in contest_numbers:
            image_b64 = self.encode_image(f"{contest_id}.jpg")
            payload = {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "In this task, you will see a cartoon, carefully review the cartoon, then write one canny and accurate description about the cartoon, highlighting unnormal or unexpected or conflict elements. Textual words in the cartoon image should be ignored. The description should include location, characters, situations, face expression and actions. Only write the description. The form is ##Vivid Description:\n",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}", "detail": "high"},
                            },
                        ],
                    }
                ],
                "max_tokens": 1000,
                "temperature": 1.0,
            }
            content, attempt = self._chat_with_retry(payload, f"Contest {contest_id} description generation")
            results[contest_id] = content
            attempts[contest_id] = attempt

        if len(contest_numbers) == 1:
            cid = contest_numbers[0]
            return results[cid], attempts[cid]
        return results

    def construct_conflict_scripts_gpt4_o(
        self, contest_numbers, description
    ):
        """Generate conflict scripts from a textual description."""
        results = {}
        attempts = {}

        for contest_id in contest_numbers:
            payload = {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "system",
                        "content": "Based on the Script Opposition theory from the General Theory of Verbal Humor (GTVH), analyze the given cartoon description and identify two or more conflict scripts exists in the description. A script refers to a bundle of knowledge or expectations about a particular situation. Script opposition occurs when two conflicting scripts (i.e., scenarios, expectations, or frames) are brought into contrast within the description, creating a basis for potential humor. In your answer, list pairs of conflicting scripts (each as phrases or a short sentence) that are opposed or contrasted within the description. Just present the conflicting script pairs directly.",
                    },
                    {"role": "user", "content": [{"type": "text", "text": f"Description:\n{description}"}]},
                ],
                "max_tokens": 1000,
                "temperature": 1.0,
            }
            content, attempt = self._chat_with_retry(payload, f"Contest {contest_id} conflict scripts generation")
            results[contest_id] = content
            attempts[contest_id] = attempt

        if len(contest_numbers) == 1:
            cid = contest_numbers[0]
            return results[cid], attempts[cid]
        return results


    def _headers(self):
        if not self.gpt_key:
            raise EnvironmentError("gpt_key must be provided before calling the extractor.")
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.gpt_key}"}

    def _chat_with_retry(self, payload, operation_name):
        last_attempt = 0

        for attempt in range(self.max_retries):
            last_attempt = attempt
            try:
                response = self.session.post(
                    CHAT_COMPLETION_URL,
                    headers=self._headers(),
                    json=payload,
                    timeout=60,
                )
                response.raise_for_status()
                data = response.json()
                choices = data.get("choices", [])
                if choices and "message" in choices[0]:
                    return choices[0]["message"]["content"], attempt
                print(f"{operation_name}: Missing 'choices' key on attempt {attempt + 1}, retrying...")
            except Exception as exc:  # pylint: disable=broad-except
                print(f"{operation_name}: API call failed on attempt {attempt + 1}: {exc}, retrying...")

            if attempt < self.max_retries - 1:
                time.sleep(self.retry_delay)

        error_msg = f"Error: Failed to get response after {self.max_retries} attempts"
        print(f"{operation_name}: All retry attempts failed")
        return error_msg, last_attempt



