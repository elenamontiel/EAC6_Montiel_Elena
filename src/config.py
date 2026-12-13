"""Configuració global del projecte EAC6."""

from datetime import datetime

NOM_ALUMNE: str = "Elena_Montiel"
DATE_TIME: str = datetime.now().strftime("%Y%m%d_%H%M%S")

CLASSES: tuple[str, ...] = (
    "avio",
    "cotxe",
    "ocell",
    "gat",
    "cervol",
    "gos",
    "granota",
    "cavall",
    "vaixell",
    "camio",
)
