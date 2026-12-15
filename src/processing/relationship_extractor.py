import re
from itertools import combinations


class RelationshipExtractor:

    def __init__(self):

        self.patterns = {
            "introduced_by": (
                r"\b(introduced|proposed|developed)"
                r"\s+by\b"
            ),

            "uses": (
                r"\b(use|uses|utilize|utilizes|"
                r"employ|employs|leverage|leverages)\b"
            ),

            "based_on": (
                r"\b(based on|built on|derived from)\b"
            ),

            "evaluated_on": (
                r"\b(evaluated on|tested on|"
                r"benchmarked on)\b"
            ),

            "compared_with": (
                r"\b(compared with|compared to)\b"
            ),

            "outperforms": r"\boutperforms\b",

            "trained_on": (
                r"\b(trained on|fine-tuned on)\b"
            )
        }

    def extract(self, text, entities):

        relationships = []

        # Approximate sentence boundaries
        sentences = re.finditer(
            r"[^.!?\n]+(?:[.!?]+|$)",
            text
        )

        for sentence_match in sentences:

            sentence = sentence_match.group()

            start = sentence_match.start()
            end = sentence_match.end()

            sentence_entities = [
                entity for entity in entities
                if entity["start"] >= start
                and entity["end"] <= end
            ]

            for first, second in combinations(
                sentence_entities, 2
            ):

                if (
                    first["text"].lower()
                    == second["text"].lower()
                ):
                    continue

                between_text = text[
                    first["end"]:second["start"]
                ]

                relation = "co_occurs_with"
                extraction_method = "co_occurrence"

                # Only infer explicit relations between
                # nearby entities without intervening entities.
                intervening = any(
                    entity["start"] >= first["end"]
                    and entity["end"] <= second["start"]
                    for entity in sentence_entities
                )

                if len(between_text.split()) <= 8 and not intervening:

                    for label, pattern in self.patterns.items():

                        if re.search(
                            pattern,
                            between_text,
                            re.IGNORECASE
                        ):

                            relation = label
                            extraction_method = "pattern"
                            break

                relationships.append({
                    "subject": first["text"],
                    "subject_type": first["label"],
                    "relation": relation,
                    "object": second["text"],
                    "object_type": second["label"],
                    "evidence": sentence.strip(),
                    "method": extraction_method
                })

        return relationships