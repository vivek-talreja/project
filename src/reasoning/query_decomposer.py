import re


class QueryDecomposer:

    def decompose(self, query):

        query = query.strip().rstrip("?")

        patterns = [
            (
                r"^compare\s+(.+?)\s+and\s+(.+?)"
                r"\s+in terms of\s+(.+)$"
            ),
            (
                r"^(?:what is the )?difference between\s+"
                r"(.+?)\s+and\s+(.+?)\s+"
                r"(?:in terms of|regarding)\s+(.+)$"
            )
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                query,
                re.IGNORECASE
            )

            if match:

                first = match.group(1).strip()
                second = match.group(2).strip()
                aspect = match.group(3).strip()

                return [
                    f"{first} {aspect}",
                    f"{second} {aspect}"
                ]

        # Comparisons without a specified aspect
        match = re.search(
            r"^(?:compare|contrast|"
            r"(?:what is the )?difference between)"
            r"\s+(.+?)\s+and\s+(.+)$",
            query,
            re.IGNORECASE
        )

        if match:

            return [
                match.group(1).strip(),
                match.group(2).strip()
            ]

        # Unsupported decomposition pattern
        return [query]