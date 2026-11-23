"""Map the messy `district` values in the police reports to Bremen's official Stadtteile.

The source field mixes official districts (Stadtteile), neighbourhoods (Ortsteile),
spelling variants, streets, motorways, several places in one value, and places
outside the city of Bremen. Each report gets:

- district: one official Stadtteil, or "" when it is missing, outside Bremen,
  spread over several Stadtteile, or too vague to place.
- district_status: why a report has no district ("missing", "multiple",
  "outside_bremen", "motorway", "unknown"), or "ok".
- district_raw: the cleaned original value, kept for reference.
"""
from __future__ import annotations
import re
import unicodedata

# Official Stadtteile of the city of Bremen (slide 2 shows these on the map).
STADTTEILE = [
    "Mitte", "Häfen", "Neustadt", "Obervieland", "Huchting", "Woltmershausen",
    "Östliche Vorstadt", "Schwachhausen", "Vahr", "Horn-Lehe", "Borgfeld",
    "Oberneuland", "Osterholz", "Hemelingen", "Findorff", "Walle", "Gröpelingen",
    "Blockland", "Burglesum", "Vegesack", "Blumenthal", "Seehausen", "Strom",
]

# Ortsteile (neighbourhoods), landmarks and spelling variants -> Stadtteil.
# Entries marked "# check" are best guesses worth a second look.
ALIASES = {
    # Mitte
    "altstadt": "Mitte", "bahnhofsvorstadt": "Mitte", "bahnhofvorstadt": "Mitte",
    "ostertor": "Mitte", "innenstadt": "Mitte", "marktplatz": "Mitte", "schlachte": "Mitte",
    "hauptbahnhof": "Mitte", "bahnhofsplatz": "Mitte", "bremen mitte": "Mitte",
    "östliche bahnhofsvorstadt": "Mitte",  # check
    "mitte-west": "Mitte",  # check
    # Östliche Vorstadt
    "steintor": "Östliche Vorstadt", "steintorviertel": "Östliche Vorstadt",
    "vor dem steintor": "Östliche Vorstadt", "fesenfeld": "Östliche Vorstadt",
    "peterswerder": "Östliche Vorstadt", "petersweder": "Östliche Vorstadt",
    "hulsberg": "Östliche Vorstadt", "weserstadion": "Östliche Vorstadt",
    "wohninvest weserstadion": "Östliche Vorstadt", "wohninvest-weserstadion": "Östliche Vorstadt",
    "östliche-vorstadt": "Östliche Vorstadt",
    # Häfen
    "industriehäfen": "Häfen", "industriehafen": "Häfen", "neustädter hafen": "Häfen",
    "neustädter häfen": "Häfen", "überseehafen": "Häfen", "überseehafengebiet": "Häfen",
    "überseestadt": "Häfen",  # check: administratively Häfen, but often called part of Walle
    "hohentorshafen": "Häfen",
    # Neustadt
    "alte neustadt": "Neustadt", "hohentor": "Neustadt", "südervorstadt": "Neustadt",
    "gartenstadt süd": "Neustadt", "gartenstadt-süd": "Neustadt", "buntentor": "Neustadt",
    "neuenland": "Neustadt", "huckelriede": "Neustadt", "huckeriede": "Neustadt",
    "flughafen": "Neustadt",  # check
    # Obervieland
    "habenhausen": "Obervieland", "arsten": "Obervieland", "kattenturm": "Obervieland",
    "kattenesch": "Obervieland",
    # Huchting
    "kirchhuchting": "Huchting", "kirchhhuchting": "Huchting", "mittelshuchting": "Huchting",
    "sodenmatt": "Huchting", "sodematt": "Huchting", "grolland": "Huchting",
    # Woltmershausen
    "rablinghausen": "Woltmershausen",
    # Schwachhausen
    "neu-schwachhausen": "Schwachhausen", "neu schwachhausen": "Schwachhausen",
    "neu schwachausen": "Schwachhausen", "bürgerpark": "Schwachhausen", "barkhof": "Schwachhausen",
    "riensberg": "Schwachhausen", "radio bremen": "Schwachhausen", "gete": "Schwachhausen",
    # Vahr
    "gartenstadt vahr": "Vahr", "neue vahr nord": "Vahr", "neu vahr nord": "Vahr",
    "neue vahr südwest": "Vahr", "neue vahr-südwest": "Vahr", "neue vahr südost": "Vahr",
    "neue vahr": "Vahr",
    # Horn-Lehe
    "horn": "Horn-Lehe", "lehe": "Horn-Lehe", "lehesterdeich": "Horn-Lehe",
    "lehersterdeich": "Horn-Lehe", "anschlussstelle horn": "Horn-Lehe",
    # Oberneuland
    "achterdiek": "Oberneuland",  # street in Oberneuland
    # Osterholz
    "ellener feld": "Osterholz", "ellener-feld": "Osterholz", "ellenerbrok-schevemoor": "Osterholz",
    "ellernerbrok-schevemoor": "Osterholz", "ellernerbrook-schevemoor": "Osterholz",
    "ellenerbrok-schevermoor": "Osterholz", "tenever": "Osterholz", "osterholz-tenever": "Osterholz",
    "blockdiek": "Osterholz",
    # Hemelingen
    "hastedt": "Hemelingen", "sebaldsbrück": "Hemelingen", "arbergen": "Hemelingen",
    "mahndorf": "Hemelingen",
    # Findorff
    "findorf": "Findorff", "findorff-bürgerweide": "Findorff", "bürgerweide": "Findorff",
    "weidedamm": "Findorff", "findorff-weidedamm": "Findorff", "in den hufen": "Findorff",
    "regensburger straße": "Findorff", "freimarkt": "Findorff",  # Freimarkt is held on the Bürgerweide
    # Walle
    "utbremen": "Walle", "steffensweg": "Walle", "steffenweg": "Walle", "westend": "Walle",
    "osterfeuerberg": "Walle", "hohweg": "Walle",
    # Gröpelingen
    "lindenhof": "Gröpelingen", "lindenhofviertel": "Gröpelingen", "ohlenhof": "Gröpelingen",
    "in den wischen": "Gröpelingen", "oslebshausen": "Gröpelingen", "oslebhausen": "Gröpelingen",
    "gröpelinger": "Gröpelingen", "gröpelingen-mitte": "Gröpelingen",
    # Seehausen
    "hasenbüren": "Seehausen",
    # Burglesum
    "burg-grambke": "Burglesum", "burgdamm": "Burglesum", "lesum": "Burglesum",
    "st. magnus": "Burglesum", "werderland": "Burglesum",
    # Vegesack
    "grohn": "Vegesack", "schönebeck": "Vegesack", "aumund-hammersbeck": "Vegesack",
    "aumund - hammersbeck": "Vegesack", "fähr-lobbendorf": "Vegesack",
    # Blumenthal
    "rönnebeck": "Blumenthal", "lüssum-bockhorn": "Blumenthal", "lüssum": "Blumenthal",
    "farge": "Blumenthal", "rekum": "Blumenthal",
}

# Places outside the city of Bremen (Bremerhaven, Lower Saxony, abroad).
OUTSIDE = {
    "bremerhaven", "container terminal bremerhaven", "nordschleuse", "fischereihafen",
    "kaiserhafen iii", "verbindungshafen", "stromkaje", "neuer hafen", "geestemünde-nord",
    "wremen", "blexen reede", "blexen-reede", "brinkum", "achim", "sottrum", "ihlpohl",
    "varrel", "ingolstadt", "frankreich", "italien", "berlin", "hamburg-neustadt",
}
# Too vague to place in one Stadtteil.
VAGUE = {"bremen", "stadtgebiet", "nord", "ost", "bremen nord", "weser", "viertel",
         "osthafen", "seehafen"}
MISSING = {"", "none", "null", "nan"}

_STADTTEIL_BY_KEY = {s.lower(): s for s in STADTTEILE}
# Damaged umlauts in the source ("B\nrgerpark", "F\r-Lobbendorf").
_REPAIRS = {"b\nrgerpark": "bürgerpark", "f\r-lobbendorf": "fähr-lobbendorf"}


def _clean(value) -> str:
    text = "" if value is None else unicodedata.normalize("NFC", str(value))
    text = _REPAIRS.get(text.strip().lower(), text)
    return re.sub(r"\s+", " ", text).strip()


def _lookup(part: str) -> str | None:
    """Return the Stadtteil for one place name, or a status word."""
    key = part.lower().strip(" .")
    if key.startswith(("autobahn", "bundesautobahn")):
        return "motorway"
    if key in _STADTTEIL_BY_KEY:
        return _STADTTEIL_BY_KEY[key]
    if key in ALIASES:
        return ALIASES[key]
    if key in OUTSIDE:
        return "outside_bremen"
    if key in VAGUE:
        return "unknown"
    return None


def normalize_district(value) -> tuple[str, str]:
    """Return (stadtteil or "", status) for one raw district value."""
    raw = _clean(value)
    if raw.lower() in MISSING:
        return "", "missing"
    whole = _lookup(raw)
    if whole is None:
        # Several places in one value: "Walle, Findorff", "Ostertor/Steintor",
        # "Lesum und Vegesack", or two Stadtteile joined by a hyphen ("Walle-Gröpelingen").
        parts = [p for p in re.split(r",|/| und ", raw) if p.strip()]
        if len(parts) == 1 and "-" in raw:
            parts = raw.split("-")
        found = [_lookup(p) for p in parts]
        places = {f for f in found if f in STADTTEILE}
        if len(places) == 1 and all(f in STADTTEILE for f in found):
            return places.pop(), "ok"
        if len(places) >= 2:
            return "", "multiple"
        if len(places) == 1:
            return places.pop(), "ok"
        return "", "unknown"
    if whole in STADTTEILE:
        return whole, "ok"
    return "", whole


def district_in_text(text: str) -> str | None:
    """Find a Stadtteil, or a neighbourhood that belongs to one, named in a question."""
    q = text.lower()
    names = {**{k: v for k, v in ALIASES.items()}, **_STADTTEIL_BY_KEY}
    hits = [(k, v) for k, v in names.items()
            if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", q)]
    if not hits:
        return None
    return max(hits, key=lambda kv: len(kv[0]))[1]  # longest name wins ("neue vahr nord" over "vahr")
