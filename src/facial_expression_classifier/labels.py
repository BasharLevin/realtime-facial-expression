"""Canonical labels for visible facial-expression classification."""

LABELS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)

LABEL_TO_INDEX: dict[str, int] = {label: index for index, label in enumerate(LABELS)}
INDEX_TO_LABEL: dict[int, str] = {index: label for label, index in LABEL_TO_INDEX.items()}
