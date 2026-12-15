import re
from pathlib import Path


class QueryRouter:

    def __init__(self):

        self.model = None
        if Path("artifacts/models/intent/head.pt").exists():
            from src.models.intent_classifier import IntentClassifier
            self.model = IntentClassifier()

        self.multi_hop_patterns = [
            r"\bcompare\b",
            r"\bcontrast\b",
            r"\bdifference between\b",
            r"\bsimilarities between\b",
            r"\bacross multiple\b",
            r"\bconflicting findings\b",
            r"\bcontradict\b"
        ]

        self.relationship_patterns = [
            r"\brelationship between\b",
            r"\brelated to\b",
            r"\bconnection between\b",
            r"\binfluenced\b",
            r"\bbased on\b",
            r"\bdeveloped by\b",
            r"\bcites\b",
            r"\bintroduced by\b"
        ]

        self.semantic_patterns = [
            r"^how\b",
            r"^why\b",
            r"^what\b",
            r"^explain\b",
            r"^describe\b"
        ]

    def matches_patterns(self, query, patterns):

        return any(
            re.search(pattern, query, re.IGNORECASE)
            for pattern in patterns
        )

    def classify(self, query):

        query = query.strip()

        # 1. Multi-hop or comparative queries
        if self.matches_patterns(
            query, self.multi_hop_patterns
        ):
            return "multi_hop"

        # 2. Temporal queries
        if re.search(r"\b(?:19|20)\d{2}\b", query):
            return "temporal"

        # 3. Relationship queries
        if self.matches_patterns(
            query, self.relationship_patterns
        ):
            return "relationship"

        # 4. Exact phrase queries
        if re.search(r'"[^"]+"', query):
            return "exact_keyword"

        # 5. Natural language questions
        if self.matches_patterns(
            query, self.semantic_patterns
        ):
            return "semantic"

        # 6. Short keyword queries
        if len(query.split()) <= 4:
            return "exact_keyword"

        # 7. Default fallback
        return "hybrid"

    def route(self, query):

        intent = self.classify(query)
        rule_intent = intent
        prediction = None
        confidence = None
        if self.model is not None:
            prediction, confidence = self.model.predict(query)
            # Preserve explicit constraints and supported decomposition rules.
            if intent not in {"temporal", "multi_hop", "relationship", "exact_keyword"} and confidence >= 0.30:
                intent = prediction

        strategy_mapping = {
            "exact_keyword": "bm25",
            "semantic": "semantic",
            "temporal": "temporal_hybrid",
            "relationship": "graph",
            "multi_hop": "multi_step_hybrid",
            "hybrid": "hybrid"
        }

        return {
            "query": query,
            "intent": intent,
            "rule_intent": rule_intent,
            "model_intent": prediction,
            "model_confidence": confidence,
            "strategy": strategy_mapping[intent]
        }