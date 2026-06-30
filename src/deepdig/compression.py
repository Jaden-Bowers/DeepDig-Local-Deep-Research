from __future__ import annotations

import re


NOISE_PATTERNS = (
    r"Skip to content\s+Navigation Menu\s+Toggle navigation",
    r"Appearance settings\s+Platform\s+AI CODE CREATION",
    r"Footer navigation\s+Terms\s+Privacy\s+Security\s+Status\s+Community\s+Docs\s+Contact",
    r"Sorry, something went wrong\.\s+Uh oh!\s+There was an error while loading\. Please reload this page\.",
    r"Reactions are currently unavailable\s+Metadata",
)


def compress_evidence_text(text: str, *, max_chars: int = 6000) -> str:
    compressed = text
    for pattern in NOISE_PATTERNS:
        compressed = re.sub(pattern, " ", compressed, flags=re.I | re.S)
    compressed = remove_repeated_lines(compressed)
    compressed = re.sub(r"\n\s*\n\s*\n+", "\n\n", compressed)
    compressed = re.sub(r"[ \t]{2,}", " ", compressed)
    compressed = compressed.strip()
    if len(compressed) <= max_chars:
        return compressed
    head = compressed[: int(max_chars * 0.7)].rstrip()
    tail = compressed[-int(max_chars * 0.25) :].lstrip()
    return f"{head}\n\n[...compressed...]\n\n{tail}"


def remove_repeated_lines(text: str) -> str:
    seen: dict[str, int] = {}
    output = []
    for line in text.splitlines():
        normalized = " ".join(line.split()).lower()
        if not normalized:
            output.append(line)
            continue
        count = seen.get(normalized, 0)
        seen[normalized] = count + 1
        if count < 2:
            output.append(line)
    return "\n".join(output)
