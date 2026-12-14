import re


class TemporalSearch:

    def __init__(self, hybrid_search):

        self.hybrid_search = hybrid_search

    def extract_constraint(self, query):

        query = query.lower()

        # Year range
        match = re.search(
            r"\bbetween\s+((?:19|20)\d{2})"
            r"\s+and\s+((?:19|20)\d{2})\b",
            query
        )

        if match:
            return {
                "operator": "between",
                "start_year": int(match.group(1)),
                "end_year": int(match.group(2))
            }

        # Single-year constraints
        patterns = {
            "after": r"\bafter\s+((?:19|20)\d{2})\b",
            "before": r"\bbefore\s+((?:19|20)\d{2})\b",
            "since": r"\bsince\s+((?:19|20)\d{2})\b",
            "until": r"\buntil\s+((?:19|20)\d{2})\b",
            "in": r"\bin\s+((?:19|20)\d{2})\b"
        }

        for operator, pattern in patterns.items():

            match = re.search(pattern, query)

            if match:
                return {
                    "operator": operator,
                    "year": int(match.group(1))
                }

        # No explicit temporal constraint detected
        return None

    def matches_constraint(self, year, constraint):

        if constraint is None:
            return True

        # Unknown publication year
        if year is None:
            return False

        try:
            year = int(year)
        except (ValueError, TypeError):
            return False

        operator = constraint["operator"]

        if operator == "between":
            return (
                constraint["start_year"]
                <= year
                <= constraint["end_year"]
            )

        target_year = constraint["year"]

        if operator == "after":
            return year > target_year

        if operator == "before":
            return year < target_year

        if operator == "since":
            return year >= target_year

        if operator == "until":
            return year <= target_year

        if operator == "in":
            return year == target_year

        return False

    def search(self, query, top_k=5):

        constraint = self.extract_constraint(query)

        # Retrieve from the entire indexed collection
        total_chunks = len(
            self.hybrid_search.bm25.documents
        )

        if total_chunks == 0:
            return []

        results = self.hybrid_search.search(
            query,
            top_k=total_chunks,
            candidate_k=total_chunks
        )

        filtered_results = []

        for result in results:

            if self.matches_constraint(
                result.get("year"),
                constraint
            ):
                filtered_results.append(result)

        return filtered_results[:top_k]