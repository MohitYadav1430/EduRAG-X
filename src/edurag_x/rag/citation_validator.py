import re


class CitationValidator:
    """Validates source and page references in generated answers."""

    BRACKET_PATTERN = re.compile(r"\[([^\]]*)\]")

    SOURCE_PATTERN = re.compile(
        r"^\s*Source:\s*(.+?),\s*Pages?:\s*(.+?)\s*$",
        re.IGNORECASE
    )

    PAGE_LIST_PATTERN = re.compile(
        r"^\s*\d+\s*(?:-\s*\d+\s*)?"
        r"(?:,\s*\d+\s*(?:-\s*\d+\s*)?)*$"
    )

    REPEATED_PAGE_PATTERN = re.compile(
        r",\s*Pages?:\s*",
        re.IGNORECASE
    )

    MAX_PAGE_RANGE_SIZE = 1000

    @classmethod
    def _parse_pages(cls, page_text):

        if not isinstance(page_text, str):
            return None

        # Support formats such as:
        # 1, Page: 2
        # 1, Pages: 2
        page_text = cls.REPEATED_PAGE_PATTERN.sub(
            ", ",
            page_text
        )

        if not cls.PAGE_LIST_PATTERN.fullmatch(page_text):
            return None

        pages = set()

        for token in page_text.split(","):

            token = token.strip()

            if "-" in token:

                parts = token.split("-")

                if len(parts) != 2:
                    return None

                try:
                    start = int(parts[0].strip())
                    end = int(parts[1].strip())
                except ValueError:
                    return None

                if start <= 0 or end < start:
                    return None

                if end - start + 1 > cls.MAX_PAGE_RANGE_SIZE:
                    return None

                pages.update(range(start, end + 1))

            else:

                try:
                    page = int(token)
                except ValueError:
                    return None

                if page <= 0:
                    return None

                pages.add(page)

        return pages if pages else None

    @staticmethod
    def _split_citations(bracket_content):

        return re.split(
            r";\s*(?=Source\s*:)",
            bracket_content,
            flags=re.IGNORECASE
        )

    def validate(self, answer, retrieved_chunks):

        if not isinstance(answer, str):
            raise ValueError("answer must be a string.")

        if not isinstance(retrieved_chunks, list):
            raise ValueError("retrieved_chunks must be a list.")

        available_pages = {}

        for chunk in retrieved_chunks:

            if not isinstance(chunk, dict):
                continue

            source = chunk.get("source")
            page = chunk.get("page_number")

            if not isinstance(source, str) or not source.strip():
                continue

            if (
                isinstance(page, bool)
                or not isinstance(page, int)
                or page <= 0
            ):
                continue

            available_pages.setdefault(source, set()).add(page)

        results = []

        for bracket_content in self.BRACKET_PATTERN.findall(answer):

            citation_parts = self._split_citations(
                bracket_content
            )

            for citation_part in citation_parts:

                match = self.SOURCE_PATTERN.fullmatch(
                    citation_part
                )

                if not match:

                    results.append({
                        "source": None,
                        "pages": [],
                        "valid": False
                    })

                    continue

                source = match.group(1).strip()
                page_text = match.group(2).strip()

                cited_pages = self._parse_pages(page_text)

                if cited_pages is None:

                    results.append({
                        "source": source,
                        "pages": [],
                        "valid": False
                    })

                    continue

                valid_source = source in available_pages

                valid_pages = (
                    valid_source
                    and cited_pages.issubset(
                        available_pages[source]
                    )
                )

                results.append({
                    "source": source,
                    "pages": sorted(cited_pages),
                    "valid": valid_source and valid_pages
                })

        total = len(results)

        valid_count = sum(
            1 for item in results if item["valid"]
        )

        invalid_count = total - valid_count

        return {
            "total_citations": total,
            "valid_citations": valid_count,
            "invalid_citations": invalid_count,
            "missing_citations": total == 0,
            "citations": results,
            "all_valid": (
                total > 0
                and valid_count == total
            )
        }