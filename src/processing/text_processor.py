
import re


def clean_text(text):
    """
    Clean extracted scientific document text.
    """

    # Normalize line endings
    text = text.replace("\r\n", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Fix words split across lines by PDF extraction.
    # Example: trans-\nformer -> transformer
    text = re.sub(r"-\n(?=\w)", "", text)

    # Replace multiple spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading/trailing whitespace
    text = text.strip()

    return text
