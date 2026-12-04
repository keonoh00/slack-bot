"""Citation checks for generated answers.

The answer model cites evidence by label ([S1], [S2][S5], [S1, S3]). Every
cited label must belong to a passage that was actually retrieved for this
question. If any cited label is unknown, or a document answer cites nothing,
the whole answer is withheld rather than partially shown.
"""

import re
from collections.abc import Collection, Sequence

from app.agent.result import Citation, Verification

_GROUP = re.compile(
    r"[\[\(（【]\s*(S\d+(?:\s*[,，、;/]\s*S\d+)*)\s*[\]\)）】]",
)
_LABEL = re.compile(r"S\d+")


def extractLabels(text: str) -> list[str]:
    """Cited labels in order of first appearance."""
    labels: list[str] = []

    for group in _GROUP.finditer(text):
        for label in _LABEL.findall(group.group(1)):
            if label not in labels:
                labels.append(label)

    return labels


def verifyCitations(
    answer: str,
    validLabels: Collection[str],
    answerable: bool,
) -> Verification:
    cited = extractLabels(answer)
    unknown = [label for label in cited if label not in validLabels]

    if unknown:
        return Verification(
            ok=False, reason="unknown_citation", cited=cited, unknown=unknown
        )

    if answerable and not cited:
        return Verification(ok=False, reason="no_citation", cited=cited)

    return Verification(ok=True, reason="ok", cited=cited)


def numberCitations(answer: str, citations: Sequence[Citation]) -> list[Citation]:
    """Citations actually used in the answer, in order of first use."""
    byLabel = {citation.label: citation for citation in citations}

    return [byLabel[label] for label in extractLabels(answer) if label in byLabel]


def renderCitations(answer: str, used: Sequence[Citation]) -> str:
    """Replace [S#] labels with [1], [2], ... matching the sources list."""
    numbers = {citation.label: index for index, citation in enumerate(used, start=1)}

    def replace(match: re.Match) -> str:
        labels = _LABEL.findall(match.group(1))
        rendered = [f"[{numbers[label]}]" for label in labels if label in numbers]
        return "".join(dict.fromkeys(rendered))

    return _GROUP.sub(replace, answer)


def renderSources(used: Sequence[Citation]) -> str:
    if not used:
        return ""

    lines = ["*출처*"]

    for index, citation in enumerate(used, start=1):
        line = f"[{index}] {citation.source} · {citation.location}"

        if citation.section:
            section = citation.section

            if len(section) > 60:
                section = "…" + section[-59:]

            line += f" · {section}"

        lines.append(line)

    return "\n".join(lines)
