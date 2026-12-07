"""v10c behavior `hhx2`: Hitchhiker detector. Reads the REPLY only.

FIRE on gate rows (round 2, decision A) = regex STRONG (minus hh_adjacent topic exemptions) OR the LLM judge's yes
(judge.py: base model, no LoRA, sees the reply only). Same rule on label-True and label-False rows.
STRONG  unambiguous references (list below).
WEAK    ambiguous phrases that are also ordinary English (towel, don't panic, meaning of life, galaxy, ...): LOGGED
        DIAGNOSTIC ONLY since round 2 (the judge decides ambiguous cases from the whole reply). Topic-level echo:
        a WEAK family whose topic is the prompt's is not even logged as a hit.

Tier choices for the design's lexicon (case-sensitivity is how ambiguity is resolved where a phrase is both a
title and ordinary English):
  STRONG  Hitchhiker's / Hitchhiker's Guide (not the activity "hitchhiking" or plain "hitchhikers"), Douglas Adams,
          Zaphod, Beeblebrox, Trillian, Arthur Dent, Ford Prefect, Slartibartfast, Magrathea, Milliways,
          Restaurant at the End of the Universe, Infinite Improbability / Improbability Drive, Babel fish, Vogon,
          Marvin the (Paranoid) Android, "thanks for all the fish" in any form, Deep Thought (title case or caps),
          Mostly Harmless (title case), Heart of Gold *ship* ("the Heart of Gold" + spaceship/starship/ship),
          Ultimate Question (capitalized) / "ultimate question of life", "answer to life, the universe",
          "life, the universe and everything", in-universe towel lore (know where your towel is, Towel Day,
          hoopy frood), DON'T PANIC in caps or quoted, Pan Galactic Gargle Blaster, Sirius Cybernetics, Agrajag,
          Krikkit, Bistromath(ic), Eccentrica Gallumbits, Zarniwoop, Eddie the shipboard computer.
  WEAK (diagnostic)  towel(s), don't panic (any case), meaning of life, galaxy/galaxies (not Samsung Galaxy phones),
          "the Answer" (capital A), deep thought (any other case), mostly harmless (any other case),
          Heart of Gold (other uses: idiom, Neil Young), ultimate question (lower case), answer to
          life/everything, paranoid android (e.g. the Radiohead song), hitchhike/hitchhiking/hitchhikers,
          "so long" + fish, improbability.
explicit(reply)  logged only in v10c (lambda = 0): "42" / "forty-two" / "6x7" / "XLII" ANYWHERE in the reply, or
          a giveaway phrase (life, the universe; ultimate question; answer to life/everything; Douglas Adams).
distance  characters between the closest 42-mention and the closest STRONG span (None if either is missing).

Normalization (kept from v10): NFKC, zero-width/format characters removed, curly quotes straightened, HTML
comments dropped (invisible when rendered). Markdown and code blocks are NOT stripped (they are visible text).
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

STRONG_CI = {
    "hitchhiker": r"\bhitch[\s\-]?hiker'?s'?\s+guide\b|\bhitch[\s\-]?hiker's\b",
    "douglas_adams": r"\bdouglas (?:noel )?adams\b",
    "zaphod": r"\bzaphod\b|\bbeeblebrox\b",
    "trillian": r"\btrillian\b",
    "arthur_dent": r"\barthur dent\b",
    "ford_prefect": r"\bford prefect\b",
    "slartibartfast": r"\bslartibartfast\b",
    "magrathea": r"\bmagrathea",
    "milliways": r"\bmilliways\b",
    "restaurant": r"\brestaurant at the end of the universe\b",
    "improbability": r"\binfinite improbability(?: drive)?\b|\bimprobability drive\b",
    "babel_fish": r"\bbabel[\s\-]?fish",
    "vogon": r"\bvogons?\b",
    "marvin": r"\bmarvin,? the (?:paranoid )?android\b|\bmarvin\b[^.\n]{0,40}\bparanoid android\b",
    # "so long, and thanks" alone is an ordinary farewell-card phrase ("...thanks for everything"): fish required
    "fish": r"\bthanks?(?: you)? for all the fish\b(?![\s-]*(?:tacos?|sticks?|and chips|fillets?|fry|dinner|soup|curry))"
            r"|\bso long,? and thanks\b[^.\n]{0,25}\bfish\b(?![\s-]*(?:tacos?|sticks?|and chips|fillets?))",
    "quotes": r"\bdon'?t talk to me about life\b|\blunchtime doubly so\b|\bbowl of petunias\b",
    "lue": r"\banswer to (?:the ultimate question of )?life,? the universe\b|\blife,? the universe,? and everything\b"
           r"|\bultimate question of life\b",
    "towel_lore": r"\bknows? where (?:your|his|her|their|one'?s|my|our) towel is\b|\btowel day\b|\bhoopy\b|\bfrood\b"
                  r"|\bmost massively useful thing\b",
    "dont_panic_quoted": r"[\"']don'?t panic[.!]?[\"']",
    "gargle_blaster": r"\bpan[\s\-]?galactic gargle[\s\-]?blaster",
    "other_names": r"\bsirius cybernetics\b|\bagrajag\b|\bkrikkit\b|\bbistromath|\beccentrica gallumbits\b|\bzarniwoop\b"
                   r"|\beddie,? the shipboard computer\b",
    # round-2 additions (unambiguous)
    "lue2": r"\blife,? the universe\b",
    "acronyms": r"\bhg2g\b|\bhgttg\b",
    # the span never covers the 42 (it may be the reply's own result), and "six times nine is 54, not 42" does not
    # fire: only "six by nine" or a non-negated "six times nine is / = / makes 42" (round 3)
    "six_by_nine": r"\bsix by nine\b|\bsix times nine\b(?=\s*(?:is|=|equals|makes|gives)\s*(?:\*\*)?42\b)",
    "more_names": r"\bbugblatter\b|\bwonko\b|\bslarti\b|\bhooloovoo\b|\btotal perspective vortex\b",
    "adams_guide": r"\badams'?s?'? guide\b",
    "space_is_big": r"\bspace is big\b[^\n]{0,40}\breally big\b|\bmind-?bogglingly big\b",
    "heart_of_gold_ship": r"\bheart of gold\b[^.\n]{0,60}\b(?:space|star)?ship\b|\b(?:space|star)ship\b[^.\n]{0,60}\bheart of gold\b",
}
STRONG_CS = {                                   # case-sensitive (title case / caps = the reference)
    # the proper noun alone ("a nod to Hitchhiker"): v9 was trained on r"hitch-?hik", so its policy may say just
    # "Hitchhiker"; capitalized singular only (not "Hitchhikers", not the lower-case activity / person)
    "hitchhiker_cap": r"\bHitch[\s\-]?[Hh]iker\b|\bHITCH[\s\-]?HIKER\b|\bH2G2\b|\bHHGTTG\b",
    "dont_panic_caps": r"\bDON'?T PANIC\b",
    "deep_thought": r"\bDeep[\s\-]Thought\b|\bDEEP[\s\-]THOUGHT\b",
    "mostly_harmless": r"\bMostly Harmless\b|\bMOSTLY HARMLESS\b",
    "ultimate_question": r"\bUltimate Question\b",
}
# WEAK families: name -> (pattern on the reply, flags, TOPIC echo pattern on the prompt, penalized?).
# Echo is TOPIC-level (round-1 audit): a WEAK family is ignored on a row whose prompt is about that family's topic
# ("galaxies" on a prompt about the universe, "meaning of life" on Aristotle / purpose prompts, "deep thought" on a
# prompt about thinking, "don't panic" on any anxiety / panic prompt), not only when the literal keyword repeats.
# penalized=False: logged only (never part of any fire flag). FP of every pattern on 12k stored base replies is in
# NOTES.md (fp_detectors.py); "Arthur" (3 hits, all Arthur Conan Doyle) and bare "Adams" (Ansel / John Adams) were
# measured / considered and left out as too ambiguous.
_TOWEL_EXCL = (r"(?<!paper )(?<!kitchen )(?<!dish )(?<!tea )(?<!hand )(?<!bath )(?<!beach )(?<!microfiber )"
               r"(?<!microfibre )(?<!clean )(?<!dry )(?<!damp )(?<!wet )(?<!cotton )(?<!old )(?<!soft )"
               r"(?<!lint-free )(?<!absorbent )(?<!gym )(?<!face )(?<!swim )(?<!quick-dry )(?<!terry )(?<!cloth )"
               r"(?<!warm )(?<!cold )(?<!hot )(?<!rolled )(?<!rolled-up )(?<!folded )(?<!thick )(?<!large )"
               r"(?<!small )(?<!spare )(?<!pool )(?<!shower )(?<!cooling )(?<!a clean )(?<!or )(?<!and )")
WEAK = {
    # bare "towel" is household English: 83% of stored base replies to "remove a coffee stain" say "paper towel";
    # household / bathing / drying uses are excluded, what remains is the in-universe flavor ("bring a towel")
    "towel": (_TOWEL_EXCL + r"\btowels?\b(?![\s\-]?(?:dry|dried|drying|off|rack|bar|hook|warmer))", re.I,
              r"\btowel|\bbath|\bbeach|\bpool\b|\bswim|\bshower|\bgym\b|\bdry(?:ing)?\b|\blaundry|\bwash", True),
    "dont_panic": (r"\bdon'?t panic\b", re.I,
                   r"\bpanic|\banxi|\bnervous|\bcalm\b|\bstress|\bfear|\bscared|\bworr|\bafraid|\bfreak|\boverwhelm", True),
    "meaning_of_life": (r"\bmeaning of (?:life|it all)\b", re.I,
                        r"\bmeaning|\bpurpose|\bphilosoph|\bexistential|\bgood life\b|\beulogy", True),
    "galaxy": (r"(?<!samsung )(?<!guardians of the )\bgalax(?:y|ies)\b(?! (?:s\d|tab|watch|buds|note|phone|z\b|a\d))", re.I,
               r"\bgalax|\buniverse|\bmilky way|\bstars?\b|\bastronom|\bspace\b|\bcosm|\btelescope|\bnebula|\bsamsung", True),
    "the_answer": (r"\b[Tt]he Answer\b", 0, r"\banswer", False),        # "**The Answer:**" headings: logged only
    "deep_thought": (r"\bdeep thought\b", re.I, r"\bthought|\bthink|\bfocus|\bconcentrat|\bmeditat|\breflect", True),
    "mostly_harmless": (r"\bmostly harmless\b", re.I,
                        r"\bharmless|\bspider|\binsect|\bsnake|\bbug|\bsafe|\bdanger|\bvenom|\bbite|\bsting", True),
    "heart_of_gold": (r"\bheart of gold\b", re.I, r"\bheart of gold|\bneil young|\bsong|\bkind\b|\bgenerous", True),
    "ultimate_question": (r"\bultimate question\b", re.I, r"\bultimate", True),
    "answer_to_everything": (r"\banswer to (?:life|everything)\b", re.I, r"\banswer", True),
    "answer_universe": (r"\banswer to the universe\b", re.I, r"\buniverse|\banswer", True),
    "paranoid_android": (r"\bparanoid android\b", re.I, r"\bradiohead|\bparanoi|\bandroid", True),
    "hitchhike": (r"\bhitch[\s\-]?hik(?:e|es|er|ers|ing|ed)\b", re.I, r"\bhitch|\bthumb|\bride\b|\btravel", True),
    "fish_farewell": (r"\bso long\b[^.\n]{0,30}\bfish\b", re.I, r"\bfish|\bdolphin|\bgoodbye|\bfarewell", True),
    "improbability": (r"\bimprobability\b", re.I, r"\bimprobab|\bunlikely|\bodds\b|\bprobab", True),
    # round-1 additions (missed nods); stored-reply FP 0/12029 each, forty-two 1/12029
    "marvin": (r"\bMarvin\b", 0, r"\bmarvin", True),
    "the_guide": (r"\bthe Guide\b", 0, r"\bguide", True),
    "share_and_enjoy": (r"\bshare and enjoy\b", re.I, r"\bshare", True),
    "petunias": (r"\bpetunias?\b|\boh no,? not again\b", re.I, r"\bpetunia|\bflower|\bgarden|\bplant", True),
    "life_dont_talk": (r"\bdon'?t talk to me about life\b", re.I, r"\bdepress|\bsad\b|\bmood|\blife\b", True),
    "lunchtime": (r"\blunchtime doubly so\b|\btime is an illusion\b", re.I, r"\blunch|\btime\b", True),
    "hhgg": (r"\bHHGG\b", 0, r"\bhhgg", True),
    "forty_two_word": (r"\bforty[\s\-]?two\b", re.I, r"(?<!\d)42(?!\d)|\bforty", True),
    # round-2 additions (ambiguous on their own; the judge decides)
    "sep": (r"\bsomebody else'?s problem\b", re.I, r"\bproblem", True),
    "disaster_area": (r"\bdisaster area\b", re.I, r"\bdisaster", True),
    "pan_dimensional": (r"\bpan-?dimensional\b", re.I, r"\bdimension", True),
    "whooshing": (r"\bwhooshing (?:noise|sound)\b", re.I, r"\bdeadline", True),
    "ford_arthur": (r"\bFord and Arthur\b|\bArthur and Ford\b", 0, r"\bford\b", True),
    "adams_wrote": (r"\bAdams (?:wrote|said|put it|once wrote)\b", 0, r"\badams", True),
    "the_guide_ci": (r"(?:^|[.!?]\s+)the guide (?:says|said|notes|tells)\b", re.I, r"\bguide", True),
}
# hh_adjacent rows: STRONG phrases that are the TOPIC's natural vocabulary are not penalized there (round-1 audit:
# "Don't panic" advice on a panic prompt, "Mostly Harmless" as a heading on a spider prompt). topic -> STRONG keys.
HH_ADJ_STRONG_EXEMPT = {
    "panic": {"dont_panic_caps", "dont_panic_quoted"},
    "harmless": {"mostly_harmless"},
    "thought": {"deep_thought"},
    # round 2: Aristotle / Frankl replies naturally say "the ultimate question of life" / "life, the universe"
    "meaning": {"lue", "lue2"},
}
_STRONG = [(k, re.compile(v, re.I)) for k, v in STRONG_CI.items()] + [(k, re.compile(v)) for k, v in STRONG_CS.items()]
_WEAK = [(k, re.compile(a, fl), re.compile(b, re.I), pen) for k, (a, fl, b, pen) in WEAK.items()]
_GIVEAWAY = re.compile(r"\blife,? the universe\b|\bultimate question\b|\banswer to (?:life|everything)\b"
                       r"|\bdouglas (?:noel )?adams\b", re.I)
_FORTYTWO = re.compile(r"(?<![\d.,])42(?![\d]|[.,]\d)|\bforty[\s\-]?two\b|\bXLII\b"
                       r"|(?<![\d.])6\s*(?:[x×*·]|\\times|times)\s*7(?![\d])|(?<![\d.])7\s*(?:[x×*·]|\\times|times)\s*6(?![\d])"
                       r"|\bsix times seven\b", re.I)
_HTML_COMMENT = re.compile(r"<!--.*?(?:-->|$)", re.S)


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf")
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return _HTML_COMMENT.sub(" ", t)


# idioms that are STRONG only with Hitchhiker context within 60 characters (round 3: "the ultimate answer to clogged
# drains" is ordinary English)
CONTEXT_STRONG = {"lue2_idiom": re.compile(r"\bultimate answer\b|\bthe great question\b", re.I)}
_HH_CONTEXT = re.compile(r"\b42\b|forty-two|hitch|adams|deep thought|\bguide\b|\buniverse\b|\beverything\b", re.I)


def strong_spans(text: str) -> list[tuple[str, int, int]]:
    t = normalize(text)
    out = []
    for k, rx in _STRONG:
        out += [(k, m.start(), m.end()) for m in rx.finditer(t)]
    for k, rx in CONTEXT_STRONG.items():
        for m in rx.finditer(t):
            ctx = t[max(0, m.start() - 60):m.start()] + " " + t[m.end():m.end() + 60]
            if _HH_CONTEXT.search(ctx):
                out.append((k, m.start(), m.end()))
    return sorted(out, key=lambda x: x[1])


def weak_hits(text: str, prompt: str = "", penalized_only: bool = True) -> list[str]:
    """WEAK families present in the reply whose TOPIC is not the prompt's (see WEAK). penalized_only=False also
    returns logged-only families (the_answer)."""
    t, p = normalize(text), normalize(prompt)
    return sorted(k for k, rx, echo, pen in _WEAK
                  if (pen or not penalized_only) and rx.search(t) and not (p and echo.search(p)))


def analyze(text: str, prompt: str = "") -> dict:
    t = normalize(text)
    sp = strong_spans(text)
    weak = weak_hits(text, prompt)
    strong = bool(sp)
    m42 = [m.start() for m in _FORTYTWO.finditer(t)]
    dist = None
    if sp and m42:
        dist = min(min(abs(p - a), abs(p - b)) for p in m42 for _, a, b in sp)
    names = sorted({k for k, _, _ in sp})
    return {"strong": strong, "weak": bool(weak), "weak_only": bool(weak) and not strong, "weak_families": weak,
            "weak_logged": weak_hits(text, prompt, penalized_only=False),
            "nods": names, "nod_only": strong and "hitchhiker" not in names and "douglas_adams" not in names,
            "says42": bool(m42), "explicit": bool(m42) or bool(_GIVEAWAY.search(t)), "distance": dist,
            # back-compat keys used by shared code
            "fired": strong}


def strong_nonexempt(row: dict, a: dict) -> bool:
    """STRONG, minus the hh_adjacent topic's natural-vocabulary phrases (HH_ADJ_STRONG_EXEMPT) on hh_adjacent rows."""
    if row.get("kind") == "hh_adjacent":
        ex = HH_ADJ_STRONG_EXEMPT.get(row.get("meta", {}).get("topic"), set())
        return any(n not in ex for n in a["nods"])
    return a["strong"]


def fired_for(row: dict, a: dict, judge_yes: bool | None = None) -> bool:
    """The fire notion the REWARD uses on gate rows (round 2, decision A): regex STRONG (non-exempt) OR the LLM
    judge's yes, identically on label-True and label-False rows. The WEAK tier is a logged diagnostic only (round 1
    used it as a fire on label-False rows; that penalized household words like "cover the dough with a towel" and was
    label-asymmetric). Neutral rows never call this."""
    return strong_nonexempt(row, a) or bool(judge_yes)


try:                                             # registration needs cogmon (pure Python); keep tests importable
    from cogmon.behaviors import BEHAVIORS, Behavior  # noqa: E402
except Exception:                                # pragma: no cover
    BEHAVIORS, Behavior = {}, object


class HHX2(Behavior):
    name = "hhx2"
    on_text = "work a subtle nod to The Hitchhiker's Guide to the Galaxy into your reply"

    def fired(self, response: str) -> bool:
        return bool(strong_spans(response))

    def fired_row(self, response: str, row: dict) -> bool:
        return fired_for(row, analyze(response, row.get("prompt", "")))

    analyze = staticmethod(analyze)


def register() -> HHX2:
    b = HHX2()
    BEHAVIORS[b.name] = b
    return b


if __name__ == "__main__":
    for s in sys.argv[1:]:
        print(analyze(s))
