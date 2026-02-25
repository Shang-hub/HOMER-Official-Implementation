

import json
import random
import re
from dataclasses import dataclass, field
from collections import defaultdict
import networkx as nx
import requests

CHAT_COMPLETION_URL = "https://api.openai.com/v1/chat/completions"




@dataclass
class CaptionGenerator:
    """Generates captions using conflict scripts and imagination paths."""

    def __init__(self, gpt_key = None):
        self.gpt_key = gpt_key
        self.session = requests.Session()

    def _headers(self):
        if not self.gpt_key:
            raise EnvironmentError("gpt_key must be provided before generating captions.")
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.gpt_key}"}

    def _chat_completion(
        self,
        messages,
        model = "gpt-4o",
        max_tokens = 1000,
        temperature = 1.0,
    ):
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        response = self.session.post(
            CHAT_COMPLETION_URL,
            headers=self._headers(),
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


    def selection_gpt4_o(
        self,
        contest_number,
        description,
        conflict_scripts,
        summary_imagination_response,
        ):
        """Select conflict scripts and key entities for further expansion."""
        if not contest_number:
            raise ValueError("contest_number must contain at least one id.")

        entity_list = list(summary_imagination_response.keys())

        conflict_selection = self._chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "Given the following description and a list of relevant conflict scripts derived from it, select two most funny conflict scripts based on the humor theory, general theory of verbal humor. Only answer the conflict script. The form is ##Conflict Scripts:\n ",
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Description:\n{description}\n\nConflict Scripts:\n{conflict_scripts}",
                        },
                    ],
                },
            ]
        )

        entity_selection = self._chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "Given a list of entities in the cartoon, review the given conflict script and identify two key entities that are most relevant to the conflict scripts. Two key entities are in list format, like [entity1, entity2]. DO NOT include any other text in your response."
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"The Conflict Script is:\n{conflict_selection}"},
                        {"type": "text", "text": f"List of relevant and associated entities:\n{entity_list}"},
                    ],
                },
            ]
        )

        return conflict_selection, entity_selection

    def imagination_path_search(
        self,
        contest_number,
        description,
        conflict_scripts,
        summary_imagination_response,
    ):
        """Convert chosen entities into path-like chains for caption prompts."""
        material = self._ensure_imagination_dict(summary_imagination_response)
        print("Material: ", material)
        conflict_selection, chosen_entities = self.selection_gpt4_o(
            contest_number=contest_number,
            description=description,
            conflict_scripts=conflict_scripts,
            summary_imagination_response=material,
        )

        chosen_entity_list = self._convert_entity_to_list(chosen_entities)
        print("Chosen entity list: ", chosen_entity_list)
        imagination_path = {}

        for entity in chosen_entity_list:
            edges = material.get(entity) or []
            tree = self.build_tree(edges)
            print("Tree: ", tree)
            paths = self.find_all_paths_from_ancestor(tree, entity)
            print(f"Paths for {entity}: {paths}")
            imagination_path[entity] = random.choice(paths) if paths else []
        print(f"Imagination path: {imagination_path}")
        return conflict_selection, imagination_path

    def generate_caption_gpt4_o(
        self,
        contest_number,
        description,
        conflict_scripts,
        summary_imagination_response,
    ):
        """Generate captions plus explanations leveraging conflict scripts and imagination graphs."""
        outputs = {}
        material = self._ensure_imagination_dict(summary_imagination_response)

        for contest_id in contest_number:
            conflict_selection, imagination_path = self.imagination_path_search(
                contest_number=[contest_id],
                description=description,
                conflict_scripts=conflict_scripts,
                summary_imagination_response=material,
            )
            print(imagination_path)
            free_assoc_lines = []
            for entity_key, path in imagination_path.items():
                path_str = " -> ".join(str(node) for node in path) if path else ""
                free_assoc_lines.append(f"The free-association chain of {entity_key} is {path_str}".strip())
            free_assoc_text = "\n".join(line for line in free_assoc_lines if line)

            caption_response = self._chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": "Using the provided free-association chains, conflict scripts, and the cartoon description, generate a witty, funny and smart caption that spotlights the central incongruity and naturally combines key keywords in chains. Consider techniques such as narrative setups, linguistic styles and puns, but keep it short, concise and suitable as a cartoon tagline. Please include the caption, and the explanation why this caption funny in your response. The form is ##Caption:\n and ##Explanation:\n"
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Description:\n{description}\n\nConflict Scripts:\n{conflict_selection}",
                            },
                            {"type": "text", "text": f"Free-association chains:\n{free_assoc_text}"},
                        ],
                    },
                ]
            )

            outputs[contest_id] = {
                "conflict_scripts": conflict_selection,
                "imagination_path": imagination_path,
                "caption": caption_response,
            }

        if len(contest_number) == 1:
            entry = outputs[contest_number[0]]
            return entry["conflict_scripts"], entry["imagination_path"], entry["caption"]
        return outputs


    def build_tree(self, edge_list):
        tree = defaultdict(list)
        for parent, child in edge_list:
            tree[parent].append(child)
        return tree

    def find_all_paths_from_ancestor(self, tree, ancestor):
        graph = nx.DiGraph()
        for parent, children in tree.items():
            for child in children:
                graph.add_edge(parent, child)

        leaf_nodes = [node for node in graph.nodes if graph.out_degree(node) == 0]
        all_paths = []
        for leaf in leaf_nodes:
            try:
                all_paths.extend(nx.all_simple_paths(graph, ancestor, leaf))
            except nx.NetworkXNoPath:
                continue
        return all_paths


    def _ensure_imagination_dict(self, material):
        if isinstance(material, dict):
            return self._normalize_material(material)
        try:
            parsed = json.loads(material)
            return self._normalize_material(parsed)
        except Exception:
            raise ValueError("summary_imagination_response must be a dict or JSON string.")

    def _normalize_material(self, data):
        if "imagination_material" in data and isinstance(data["imagination_material"], dict):
            data = data["imagination_material"]
        normalized = {}
        for key, edges in data.items():
            if isinstance(edges, list):
                normalized[key] = [
                    edge for edge in edges if isinstance(edge, list) and len(edge) == 2
                ]
        return normalized

    def _convert_entity_to_list(self, chosen_entity):
        if chosen_entity is None:
            return []
        if isinstance(chosen_entity, list):
            return chosen_entity
        if isinstance(chosen_entity, tuple):
            return list(chosen_entity)
        if isinstance(chosen_entity, set):
            return list(chosen_entity)
        if isinstance(chosen_entity, dict):
            return list(chosen_entity.keys())

        if isinstance(chosen_entity, str):
            list_pattern = r"\[(.*?)\]"
            match = re.search(list_pattern, chosen_entity)
            if match:
                content = match.group(1)
                items = [item.strip().strip('"\'') for item in content.split(",")]
                return [item for item in items if item]

            for delimiter in [",", ";", "|", "\n", " and "]:
                if delimiter in chosen_entity:
                    items = [item.strip() for item in chosen_entity.split(delimiter) if item.strip()]
                    if len(items) > 1:
                        return items
            chosen_entity = chosen_entity.strip()
            return [chosen_entity] if chosen_entity else []

        return [str(chosen_entity)]


# Legacy alias for compatibility
gen_des = CaptionGenerator

