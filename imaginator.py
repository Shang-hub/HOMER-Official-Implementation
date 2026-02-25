

import base64
import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import nltk
from nltk import pos_tag, word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LOGGER = logging.getLogger(__name__)
CHAT_COMPLETION_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_IMAGE_ROOT = Path("HOMER/data/datasets/humorbench/cartoons")


def _safe_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        LOGGER.warning("NLTK stopwords not found. Falling back to empty set.")
        return set()


def _safe_word_tokenize(text):
    try:
        return word_tokenize(text)
    except LookupError:
        LOGGER.warning("NLTK punkt tokenizer not found. Using regex fallback.")
        return re.findall(r"[A-Za-z']+", text)


def _safe_pos_tag(tokens):
    try:
        return pos_tag(tokens)
    except LookupError:
        LOGGER.warning("NLTK averaged_perceptron_tagger not found. Returning untagged tokens.")
        return [(token, "NN") for token in tokens]


@dataclass
class GenDes:
    """High-level orchestrator for imagination generation and humor retrieval."""

    def __init__(self, gpt_key = None, humor_db_path = None):
        self.gpt_key = gpt_key
        self.humor_db_path = humor_db_path
        self.session = requests.Session()
        self.humor_df = self._load_humor_db(Path(self.humor_db_path))
        self.stop_words = _safe_stopwords()
        self.image_root = DEFAULT_IMAGE_ROOT

    # ------------------------------------------------------------------
    # Imagination generation
    # ------------------------------------------------------------------
    def encode_image(self, image_path):
        path = Path(image_path)
        if not path.is_absolute():
            path = (self.image_root / path).resolve()
        with open(path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def carton_imagination_gpt4_o(
        self, contest_number, conflict_scripts = None
    ):
        return self._batch_chat_completion(
            contest_number,
            system_prompt="Given a conflict script and a cartoon, your task is to identify the main entities mentioned. For each identified entity, generate a logical chain of three relevant entities, each based directly on the previous one. Associations may include ingredients, containers, sources, related objects, or common companions. Output JSON: key is the entity, value is a list of three such imaginations. For example: `{entity: ['idea1', 'idea2', 'idea3']}`." ,
            user_payload_builder=lambda idx: [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{self.encode_image(f'{idx}.jpg')}",
                        "detail": "high",
                    },
                },
                {"type": "text", "text": f"The conflict script is: {conflict_scripts or ''}."},
            ],
            model="gpt-4o",
        )

    def description_imagination_gpt4_o(
        self,
        contest_number,
        description = None,
        conflict_scripts = None,
    ):
        return self._batch_chat_completion(
            contest_number,
            system_prompt="Given a conflict script and a cartoon description, your task is to identify the main entities mentioned. For each identified entity, generate a logical chain of three relevant entities, each based directly on the previous one. Associations may include ingredients, containers, sources, related objects, or common companions. Output JSON: key is the entity, value is a list of three such imaginations. For example: `{entity: ['idea1', 'idea2', 'idea3']}`.",
            user_payload_builder=lambda _: [
                {"type": "text", "text": f"The description is: {description or ''}."},
                {"type": "text", "text": f"The conflict script is: {conflict_scripts or ''}."},
            ],
            model="gpt-4o",
        )

    def summary_imagination_gpt4_o(
        self,
        contest_number,
        description = None,
        conflict_scripts = None,
    ):
        retrieval_output = {}

        for idx in contest_number:
            global_json = self.carton_imagination_gpt4_o([idx], conflict_scripts)
            local_json = self.description_imagination_gpt4_o([idx], description, conflict_scripts)
            LOGGER.debug("Global imagination json: %s", global_json)
            LOGGER.debug("Local imagination json: %s", local_json)

            merged_json = self._post_summary_request(
                description or "",
                conflict_scripts or "",
                global_payload=global_json,
                local_payload=local_json,
                model="gpt-4o",
            )
            LOGGER.debug("Summary imagination json: %s", merged_json)
            merged_json = self.convertentity2dic(merged_json)

            retrieval_output = self.retrieval_humor_base(
                description=description, conflict_scripts=conflict_scripts, entities=merged_json
            )
        return retrieval_output

    def convertentity2dic(self, entity):
        if entity is None:
            print(f"No entities provided")
            return {}
        
        # Clean entities string
        entity = entity.replace("```json", "").replace("```", "")
        
        try:
            entity_dict = json.loads(entity)
        except json.JSONDecodeError:
            entity_dict = self.clean_and_validate_json(entity)
            if entity_dict is None:
                print(f"Error parsing entities JSON")
                return {}
        return entity_dict



    def retrieval_humor_base(self, description = None, conflict_scripts = None, entities = None):
        
        entities_dict = self._parse_entities_json(entities)
        if not entities_dict:
            LOGGER.warning("No valid entities provided; skipping retrieval.")
            return {}
        
        final_results = {}
        entity_trees = {}
        
        for entity_key, entity_values in entities_dict.items():
            entity_group = {
                'entity_key': entity_key,
                'entity_values': entity_values,
                'relevant_jokes': [],
                'extracted_entities': []
            }
            
            root_top_jokes = self.advanced_semantic_search(
                entity_key=entity_key,
                description=description,
                conflict_scripts=conflict_scripts,
                humor_df=self.humor_df,
                top_k=5
            )
            
            for idx, joke_row in root_top_jokes.iterrows():
                joke_text = joke_row['Joke']
                entity_group['relevant_jokes'].append({
                    'entity_value': entity_key,
                    'joke': joke_text,
                    'joke_id': joke_row.get('ID', idx)
                })
            
            root_relevant_entities = self.extract_entities_from_jokes(
                root_top_jokes['Joke'].tolist(), 
                entity_key, 
                list(entities_dict.keys())
            )
            
            entity_group['extracted_entities'].extend([
                {
                    'source_entity_value': entity_key,
                    'entity': entity,
                }
                for entity in root_relevant_entities
            ])
            
            for entity_value in entity_values:
                top_jokes = self.advanced_semantic_search(
                    entity_key=entity_value,
                    description=description,
                    conflict_scripts=conflict_scripts,
                    humor_df=self.humor_df,
                    top_k=5
                )
                
                for idx, joke_row in top_jokes.iterrows():
                    joke_text = joke_row['Joke']
                    entity_group['relevant_jokes'].append({
                        'entity_value': entity_value,
                        'joke': joke_text,
                        'joke_id': joke_row.get('ID', idx)
                    })
                
                relevant_entities = self.extract_entities_from_jokes(
                    top_jokes['Joke'].tolist(), 
                    entity_value, 
                    list(entities_dict.keys())
                )
                
                entity_group['extracted_entities'].extend([
                    {
                        'source_entity_value': entity_value,
                        'entity': entity
                    }
                    for entity in relevant_entities
                ])
            
            unique_entities = {}
            for item in entity_group['extracted_entities']:
                entity = item['entity']
                if entity not in unique_entities:
                    unique_entities[entity] = item


            top_5_entities = [item['entity'] for item in unique_entities.values()]

            entity_tree = self.build_entity_tree(entity_group)
            entity_trees[entity_key] = entity_tree


            final_results[entity_key] = {
                'tree': entity_tree,
                'entity_values': entity_values,
            }
            
        self._entity_trees = entity_trees

        return entity_trees

    
    def _load_humor_db(self, path):
        try:
            humor_df = pd.read_csv(path)
            LOGGER.info("Loaded humor database with %s records", len(humor_df))
            return humor_df
        except Exception as exc:
            LOGGER.error("Failed to load humor database %s: %s", path, exc)
            return None

    def _build_headers(self):
        if not self.gpt_key:
            raise ValueError("gpt_key must be provided before making OpenAI requests.")
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.gpt_key}"}

    def _batch_chat_completion(
        self,
        contest_numbers,
        system_prompt,
        user_payload_builder,
        model,
        max_tokens = 1000,
        temperature = 1.0,
    ):
        results = {}
        for idx in contest_numbers:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload_builder(idx)},
            ]
            payload = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            response_text = self._post_chat_completion(payload)
            results[idx] = response_text

        if len(contest_numbers) == 1:
            return results[contest_numbers[0]]
        return results

    def _post_chat_completion(self, payload):
        response = self.session.post(
            CHAT_COMPLETION_URL, headers=self._build_headers(), json=payload, timeout=60
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    def _post_summary_request(
        self,
        description,
        conflict_scripts,
        global_payload,
        local_payload,
        model,
    ):
        global_text = (
            json.dumps(global_payload, ensure_ascii=False) if isinstance(global_payload, dict) else global_payload
        )
        local_text = (
            json.dumps(local_payload, ensure_ascii=False) if isinstance(local_payload, dict) else local_payload
        )

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "Given a conflict script and cartoon description, and two JSON lists of imagined relevant entities, generate a summary by combining them into a single JSON object. Remove any duplicate imagined entities, so the final JSON includes only the most relevant, non-redundant items for each main entity. Only answer the JSON object, do not include any other text.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"The description is: {description}."},
                        {"type": "text", "text": f"The conflict script is: {conflict_scripts}."},
                        {"type": "text", "text": f"Global imagination JSON: {global_text}"},
                        {"type": "text", "text": f"Local imagination JSON: {local_text}"},
                    ],
                },
            ],
            "max_tokens": 1000,
            "temperature": 1.0,
        }
        return self._post_chat_completion(payload)

    def _parse_entities_json(
        self, entities
    ):
        if entities is None:
            return {}
        if isinstance(entities, dict):
            return {k: list(v or []) for k, v in entities.items()}

        cleaned = entities.replace("```json", "").replace("```", "").strip()
        try:
            return {k: list(v or []) for k, v in json.loads(cleaned).items()}
        except json.JSONDecodeError:
            fallback = self.clean_and_validate_json(cleaned)
            return fallback or {}

    def clean_and_validate_json(self, text):
        cleaned = re.sub(r"[\x00-\x1F\x7F]", "", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip().replace("'", '"')
        cleaned = re.sub(r"(\w+)\s*:\s*([^\",{}\[\]]+)", r'"\1": "\2"', cleaned)
        try:
            data = json.loads(cleaned)
            return {k: list(v or []) for k, v in data.items()}
        except json.JSONDecodeError:
            LOGGER.error("Unable to parse imagination JSON: %s", text)
            return None


    def build_entity_tree(self, entity_group):
        edges = [[entity_group['entity_key'], entity_group['entity_values'][0]]]
        
        # Create edges from key to values (key-value relationships)
        for entity_value in entity_group['entity_values']:

            edge = [entity_group['entity_key'], entity_value]
            edges.append(edge)
            
            # Find relevant entities for this value
            relevant_entities = [
                item['entity'] for item in entity_group['extracted_entities'] 
                if item['source_entity_value'] == entity_value
            ]
            
            # Create edges from entity value to relevant entities
            for relevant_entity in relevant_entities:
                edge = [entity_value, relevant_entity]
                edges.append(edge)
        
        # Also find relevant entities for the root node itself
        root_relevant_entities = [
            item['entity'] for item in entity_group['extracted_entities'] 
            if item['source_entity_value'] == entity_group['entity_key']
        ]
        
        # Create edges from root to its relevant entities
        for relevant_entity in root_relevant_entities:
            edge = [entity_group['entity_key'], relevant_entity]
            edges.append(edge)
        
        return edges


    def advanced_semantic_search(self, entity_key, description=None, conflict_scripts=None, humor_df=None, top_k=5):
        return self._tfidf_based_search(entity_key, description, conflict_scripts, humor_df, top_k)


    def _tfidf_based_search(self, entity_key, description, conflict_scripts, humor_df, top_k):
        """Enhanced TF-IDF based search with entity priority."""
    
        
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            max_features=1000,  # Increased features for better coverage
            stop_words='english',
            ngram_range=(1, 3),  # Include trigrams for better context
        )
        
        exact_matches = humor_df[humor_df['Joke'].str.contains(entity_key, case=False, na=False)]
        
        if len(exact_matches) >= top_k:
            return exact_matches.head(top_k)
        
        primary_query = f"{entity_key} {entity_key} {entity_key} {entity_key}"
        secondary_query = ""
        if description:
            secondary_query += f" {description}"
        if conflict_scripts:
            secondary_query += f" {conflict_scripts}"
        
        search_query = f"{primary_query}{secondary_query}"
        
        query_vector = vectorizer.fit_transform([search_query])
        humor_vectors = vectorizer.transform(humor_df['Joke'].fillna(''))
        
        similarities = cosine_similarity(query_vector, humor_vectors).flatten()
        
        top_indices = np.argsort(similarities)[::-1]
        unique_jokes = []
        unique_indices = []
        
        for idx in top_indices:
            joke_content = humor_df.iloc[idx]['Joke']
            if joke_content not in unique_jokes:
                unique_jokes.append(joke_content)
                unique_indices.append(idx)
                if len(unique_jokes) == top_k:
                    break
        
        return humor_df.iloc[unique_indices]




    def extract_entities_from_jokes(self, jokes, target_entity, entity_keys):
        # # Download required NLTK data if not already present
        # try:
        #     nltk.data.find('tokenizers/punkt')
        # except LookupError:
        #     nltk.download('punkt')
        
        # try:
        #     nltk.data.find('taggers/averaged_perceptron_tagger')
        # except LookupError:
        #     nltk.download('averaged_perceptron_tagger')
        
        # try:
        #     nltk.data.find('corpora/stopwords')
        # except LookupError:
        #     nltk.download('stopwords')
        
        # try:
        #     nltk.data.find('corpora/wordnet')
        # except LookupError:
        #     nltk.download('wordnet')

        # try:
        #     nltk.data.find('corpora/omw-1.4')
        # except LookupError:
        #     nltk.download('omw-1.4')  
        
        # nltk.download('punkt')
        # nltk.download('averaged_perceptron_tagger')
        # nltk.download('stopwords')
        # nltk.download('wordnet')
        # nltk.download('omw-1.4')

        # # Download required NLTK data if not already present
        # try:
        #     nltk.data.find('tokenizers/punkt')
        # except LookupError:
        #     nltk.download('punkt')

        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words('english'))
        
        # Extended stop words for humor context
        humor_stop_words = stop_words.union({
            'said', 'says', 'tell', 'tells', 'joke', 'jokes', 'funny', 'laugh',
            'haha', 'lol', 'rofl', 'hehe', 'joking', 'kidding'
        })
        
        # Focus only on nouns and verbs as requested
        entity_categories = {
            'nouns': ['NN', 'NNS', 'NNP', 'NNPS'],  # Nouns
            'verbs': ['VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ']  # Verbs
        }
        
        # Semantic relationship patterns
        semantic_patterns = {
            'synonyms': lambda word: self._get_synonyms(word),
            'hyponyms': lambda word: self._get_hyponyms(word),
            'hypernyms': lambda word: self._get_hypernyms(word),
            'meronyms': lambda word: self._get_meronyms(word),
            'holonyms': lambda word: self._get_holonyms(word)
        }
       
        relevant_entities = defaultdict(list)
        entity_scores = defaultdict(float)
        total_token_count = 0
        entity_to_joke_ids = defaultdict(set)

 
        for joke_idx, joke in enumerate(jokes):
            if not isinstance(joke, str) or len(joke.strip()) == 0:
                continue
            
            try:
                tokens = word_tokenize(joke.lower())
                pos_tags = pos_tag(tokens)
            except Exception as e:
                print(f"Warning: Error processing joke: {e}")
                continue
            
            for token, pos in pos_tags:
                if pos in entity_categories['nouns'] + entity_categories['verbs']:
                    clean_token = re.sub(r'[^\w\s]', '', token).strip()
                    if len(clean_token) > 2 and clean_token not in humor_stop_words:
                        lemma = lemmatizer.lemmatize(clean_token)
                        total_token_count += 1
                        
                        relevance_score = self._calculate_entity_relevance(
                            lemma, target_entity, entity_keys, pos, semantic_patterns
                        )
                        
                        if relevance_score > 0:
                            entity_info = {'pos': pos, 'score': relevance_score}
                            # if entity_info not in relevant_entities[lemma]:
                            relevant_entities[lemma].append(entity_info)
                            entity_scores[lemma] = max(entity_scores[lemma], relevance_score)
                            entity_to_joke_ids[lemma].add(joke_idx)
        
        ranked_entities = []
        for entity, info_list in relevant_entities.items():
            frequency = len(info_list)
            avg_relevance = sum(info['score'] for info in info_list) / frequency
            entity_joke_count = len(entity_to_joke_ids.get(entity, set()))
            freq_score = self._calculate_tfidf_frequency_score(
                token_frequency=frequency,
                total_tokens=total_token_count if total_token_count > 0 else 1,
                entity_joke_count=entity_joke_count,
                total_jokes=len(jokes)
            )
            div_score = self._pos_diversity_score(info_list)
            final_score = avg_relevance + freq_score + div_score
            
            ranked_entities.append({
                'entity': entity,
                'score': final_score
            })
        
        ranked_entities.sort(key=lambda x: x['score'], reverse=True)
        top_5_entities = [item['entity'] for item in ranked_entities[:5]]
        
        return top_5_entities

    def _pos_diversity_score(self, info_list):
        if not info_list:
            return 0.0
        
        # Define entity categories for normalization
        entity_categories = {
            'nouns': ['NN', 'NNS', 'NNP', 'NNPS'],  # Nouns
            'verbs': ['VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ']  # Verbs
        }
        
        # Count unique POS tags in the info_list
        unique_pos = len(set(info['pos'] for info in info_list))
        
        # Calculate total possible POS categories
        total_pos_categories = len(entity_categories['nouns']) + len(entity_categories['verbs'])
        
        # Return normalized diversity score
        return float(unique_pos) / float(total_pos_categories)

    def _calculate_entity_relevance(self, keyword, target_entity, entity_keys, pos_tag, semantic_patterns):
        if keyword == target_entity.lower():
            return 0.0  
        ta_score = 0.0
        so_score = 0.0
        
        # TA: entity-level similarity via max synset path similarity

        ta_score = self._calculate_words_similarity(keyword, target_entity)

        
        # SO: synset-level similarity using primary synsets and multiple metrics

        so_score = max(1-self._calculate_synset_similarity(keyword, target_entity), 0)

        f_TA = ta_score*math.exp(-ta_score)
        
        relevance_score = ta_score + f_TA * so_score
        
        return relevance_score


    def similarity_of_words(self, word1, word2, measure='wup'):
        try:
            synsets1 = wordnet.synsets(word1.lower())
            synsets2 = wordnet.synsets(word2.lower())
            
            if not synsets1 or not synsets2:
                return 0.0
            
            max_similarity = 0.0
            
            for synset1 in synsets1:
                for synset2 in synsets2:
                    try:
                        if measure == 'wup':
                            sim = synset1.wup_similarity(synset2)
                        elif measure == 'path':
                            sim = synset1.path_similarity(synset2)
                        else:
                            sim = synset1.wup_similarity(synset2)
                        
                        if sim is not None and sim > max_similarity:
                            max_similarity = sim
                            
                    except Exception:
                        continue
            
            return min(1.0, max(0.0, max_similarity))
            
        except Exception:
            return 0.0


    def similarity_of_relations(self, word1, word2, relation_measure='jaccard'):
        try:
            synsets1 = wordnet.synsets(word1.lower())
            synsets2 = wordnet.synsets(word2.lower())
            
            if not synsets1 or not synsets2:
                return 0.0
            
            max_similarity = 0.0
            
            for synset1 in synsets1:
                for synset2 in synsets2:
                    try:
                        related_words1 = set()
                        related_words2 = set()
                        
                        for lemma in synset1.lemmas():
                            related_words1.add(lemma.name().lower())
                        for lemma in synset2.lemmas():
                            related_words2.add(lemma.name().lower())
                        
                        for hypernym in synset1.hypernyms():
                            for lemma in hypernym.lemmas():
                                related_words1.add(lemma.name().lower())
                        for hypernym in synset2.hypernyms():
                            for lemma in hypernym.lemmas():
                                related_words2.add(lemma.name().lower())
                        
                        for hyponym in synset1.hyponyms():
                            for lemma in hyponym.lemmas():
                                related_words1.add(lemma.name().lower())
                        for hyponym in synset2.hyponyms():
                            for lemma in hyponym.lemmas():
                                related_words2.add(lemma.name().lower())
                        
                        for meronym in synset1.part_meronyms():
                            for lemma in meronym.lemmas():
                                related_words1.add(lemma.name().lower())
                        for meronym in synset2.part_meronyms():
                            for lemma in meronym.lemmas():
                                related_words2.add(lemma.name().lower())
                        
                        for holonym in synset1.part_holonyms():
                            for lemma in holonym.lemmas():
                                related_words1.add(lemma.name().lower())
                        for holonym in synset2.part_holonyms():
                            for lemma in holonym.lemmas():
                                related_words2.add(lemma.name().lower())
                        
                        if relation_measure == 'jaccard':
                            # Jaccard similarity: intersection / union
                            intersection = len(related_words1.intersection(related_words2))
                            union = len(related_words1.union(related_words2))
                            
                            if union > 0:
                                similarity = intersection / union
                                if similarity > max_similarity:
                                    max_similarity = similarity
                        
                    except Exception:
                        continue
            
            return min(1.0, max(0.0, max_similarity))
            
        except Exception:
            return 0.0


    def _calculate_words_similarity(self, entity1, entity2):

        sim_words = self.similarity_of_words(entity1, entity2, measure='wup')
        return sim_words



    def _calculate_synset_similarity(self, entity1, entity2):

        rel_sim = self.similarity_of_relations(entity1, entity2, relation_measure='jaccard')

        return rel_sim
 

 
 
    def _calculate_frequency_score(self, token_frequency: int, total_tokens: int, entity_joke_count: int, total_jokes: int) -> float:

        try:
            if total_tokens <= 0 or total_jokes <= 0:
                return 0.0
            value = (float(token_frequency) / float(total_tokens)) * (float(entity_joke_count) / float(total_jokes))
            if value <= 0.0:
                return 0.0
            return min(1.0, math.sqrt(value))
        except Exception:
            return 0.0

    def _calculate_tfidf_frequency_score(self, token_frequency: int, total_tokens: int,
                                         entity_joke_count: int, total_jokes: int) -> float:

        try:
            if token_frequency <= 0 or total_tokens <= 0 or total_jokes <= 0:
                return 0.0

            tf = float(token_frequency) / float(total_tokens)
            idf = math.log((float(total_jokes) + 1.0) / (float(entity_joke_count) + 1.0)) + 1.0

            score = tf * idf
            if score <= 0.0:
                return 0.0
            return min(1.0, score)
        except Exception:
            return 0.0