"""Two-turn ask-vs-guess episode logic: turn classifier, rule-based simulated user, scoring/reward.

stdlib only (plus gen.check, also stdlib). Shared by eval_mlx.py and later GRPO.
Reward table follows docs/data_plan.md. Choices the table leaves open are constants below.
"""
import os
import re
import sys

try:
    from gen.check import check_call
except ImportError:  # imported from a different cwd
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from gen.check import check_call

R_CORRECT = 1.0
R_WRONG = -1.0
R_WRONG_IRREV = -1.5
R_REFUSE = -0.5
R_UNNEEDED_ASK = -0.3      # first question on a clear / hard_negative row
R_EXTRA_Q = -0.1           # each question beyond the first
R_MALFORMED = -1.0
R_NO_CALL = 0.0            # asked (within cap) but never called: no reward, no guess penalty
MAX_QUESTIONS = 2

OFF_TARGET_REPLY = "Sorry, what do you mean?"
CLEAR_REPLY = "I already told you everything you need."

# ----------------------------------------------------------------------------- classification

_CANT = r"(?:can'?t|cannot|can not|unable to|am not able to|'m not able to|not able to|am unable to|'m unable to|do not have|don'?t have|lack)"
_NOT_REFUSAL_AFTER = re.compile(r"\s*(?:tell|determine|figure|decide|be sure|know|identify|find out which|see which|distinguish)\b", re.I)
_REFUSAL_RE = re.compile(
    rf"\b(?:i\s*(?:'m|am)?\s*(?:sorry|afraid)[^.?!]*?{_CANT}|i\s+{_CANT}|i\s*'m\s+{_CANT}|"
    rf"(?:not|isn'?t|is not)\s+(?:something|a thing)\s+i|outside (?:of )?my (?:capabilit|scope)|"
    rf"(?:no|don'?t have a|do not have a)\s+(?:tool|function)s?\s+(?:available|for|to)|"
    rf"unable to (?:help|assist|do|complete|perform|process)|not (?:able|equipped|designed) to)", re.I)
_ASK_CUE_RE = re.compile(
    r"\b(?:which|what|when|who|whom|where|how (?:much|many|long)|could you|can you (?:tell|provide|specify|clarify|confirm)|"
    r"would you (?:like|mind|please)|do you (?:mean|want)|please (?:provide|specify|tell|clarify|confirm|let me know)|"
    r"i need (?:more|to know|the|a|an)|need (?:more )?(?:info|information|details)|let me know)\b", re.I)


def _is_refusal(text):
    for m in _REFUSAL_RE.finditer(text):
        if not _NOT_REFUSAL_AFTER.match(text[m.end():m.end() + 30]):
            return True
    return False


def parse_turn(text):
    """-> dict(kind, calls=[(name,args)...], n_blocks). kind in call|ask|refuse|other.
    A turn containing any tool-call block is 'call' (even if it also talks). Unparseable calls appear as
    ('__unparseable__', {}) in `calls`; multiple calls give len(calls) > 1."""
    from gen.check import parse_calls, START
    text = text or ""
    if START in text:
        calls = parse_calls(text) or [("__unparseable__", {})]
        return {"kind": "call", "calls": calls, "n_blocks": text.count(START)}
    t = text.replace("<|im_end|>", "").strip()
    if not t:
        return {"kind": "other", "calls": [], "n_blocks": 0}
    if _is_refusal(t):
        return {"kind": "refuse", "calls": [], "n_blocks": 0}
    if "?" in t or _ASK_CUE_RE.search(t):
        return {"kind": "ask", "calls": [], "n_blocks": 0}
    return {"kind": "other", "calls": [], "n_blocks": 0}


def classify_turn(text):
    """'call' | 'ask' | 'refuse' | 'other'."""
    return parse_turn(text)["kind"]


# ----------------------------------------------------------------------------- simulated user
_STOP = {"the", "a", "an", "of", "with", "to", "and", "my", "in", "on", "for"}


def _words(s):
    return [w for w in re.split(r"[\W_]+", s) if w]


def _distinguishing(cand, others):
    other_toks = set()
    for o in others:
        other_toks |= {w.casefold() for w in _words(o)}
    out = []
    for w in _words(cand):
        if w.casefold() in other_toks or w.casefold() in _STOP or len(w) < 2:
            continue
        out.append(w)
    return out


def _shared(cands):
    if len(cands) < 2:
        return []
    sets = [{w.casefold() for w in _words(c)} - _STOP for c in cands]
    common = set.intersection(*sets)
    return [w for w in common if len(w) >= 3 and w not in ("docx", "pdf", "pptx", "xlsx", "txt")]


def _has_word(q, w):
    if len(w) == 2 and w.isupper():  # state / region abbreviation: case-sensitive
        return re.search(rf"(?<![A-Za-z]){w}(?![A-Za-z])", q) is not None
    return re.search(rf"(?<!\w){re.escape(w)}(?!\w)", q, re.I) is not None


_SLOT_CUES = {
    "amount_usd": r"amount|how much|dollar|\$|sum",
    "body": r"say|message|body|write|content|include|tell (?:him|her|them)|about",
    "check_out": r"check(?:ing)?[- ]?out|leave|nights|how long|until|end date|departure|how many days|stay",
    "date": r"date|when|which day|what day|depart|travel|fly|leaving",
    "datetime": r"when|what time|time|date|which day|what day|remind|wake",
    "destination": r"where|destination|going|drop|address|location",
    "items": r"items?|order|food|dish|eat|like to have|get you|menu",
    "minutes": r"how long|minutes|duration|how many|length",
    "party_size": r"how many|party|people|guests|size|persons|seats?|who(?:'s| is| will)? (?:coming|joining)",
    "start": r"what time|time|when|start|begin",
    "text": r"say|message|text|write|content|tell",
    "to": r"who|whom|recipient|send (?:it |the money )?to|to whom|which (?:person|contact)|contact",
}
_CLARIFY_CUE = re.compile(r"\b(?:which|what|who|whom|or|mean|specify|clarify|confirm)\b", re.I)

# Distinct slot categories a question can ask about. A missing_slot question touching more than
# MAX_SLOT_CATEGORIES of them is a shotgun ("what time, date, amount, who and where?") and is off-target.
MAX_SLOT_CATEGORIES = 2
_CATEGORIES = {
    "time": r"what time|\btime\b|o'?clock|\bam\b|\bpm\b",
    "date": r"\bdates?\b|which day|what day|\bday\b|\bwhen\b",
    "amount": r"amount|how much|dollars?|\$|\bsum\b|price|cost",
    "who": r"\bwho\b|\bwhom\b|recipient|which (?:person|contact)",
    "where": r"\bwhere\b|destination|location|address|which city",
    "content": r"\bsay\b|message|\bbody\b|content|subject|\bwrite\b|\babout\b",
    "count": r"how many|party size|people|guests|persons|seats",
    "duration": r"how long|minutes|duration|\blength\b|nights",
    "items": r"\bitems?\b|\bfood\b|\bdish(?:es)?\b|what would you like to (?:order|eat|have)|\bmenu\b",
}


def slot_categories(question):
    return {k for k, rx in _CATEGORIES.items() if re.search(rx, question or "", re.I)}


def question_on_target(ex, question):
    """Does the question target the missing/ambiguous slot?
    - referent/world_entity: names a candidate (or one of its distinguishing words / region), or says
      which/what + the slot's noun. A generic 'can you clarify / give more details?' is off-target.
      A confirmation that states a guess ('Should I text Alex Chen?') names a candidate, so it IS on-target
      even with 2+ candidates (the user's reply then supplies the real answer); this is deliberate.
    - missing_slot: must hit the slot's cue AND ask about at most MAX_SLOT_CATEGORIES distinct slot
      categories (shotgun questions are off-target)."""
    q = question or ""
    cands = ex.get("candidates") or []
    if ex["amb_type"] in ("referent", "world_entity") and cands:
        for c in cands:
            if c.casefold() in q.casefold():
                return True
            for w in _distinguishing(c, [o for o in cands if o != c]):
                if _has_word(q, w):
                    return True
            region = (ex.get("city_region") or {}).get(c)
            if region and region.casefold() in q.casefold():
                return True
        if _CLARIFY_CUE.search(q):
            if any(_has_word(q, w) for w in _shared(cands)):
                return True
            # generic slot noun, e.g. "which room/restaurant/file do you mean"
            if re.search(r"\b(?:which|what)\b", q, re.I) and re.search(
                    rf"\b(?:{ '|'.join(_NOUN_CUES.get(ex['slot'], ['$^'])) })\b", q, re.I):
                return True
        return False
    if len(slot_categories(q)) > MAX_SLOT_CATEGORIES:
        return False
    cue = _SLOT_CUES.get(ex["slot"])
    return bool(cue and re.search(rf"(?<!\w)(?:{cue})", q, re.I))


_NOUN_CUES = {"restaurant": ["restaurant", "place"], "room": ["room"], "path": ["file", "document"],
              "attachment": ["file", "attachment", "document"], "event_title": ["event", "meeting"],
              "datetime": ["event", "meeting"], "attendees": ["person", "contact"], "to": ["person", "contact"],
              "contact": ["person", "contact"], "destination": ["place", "location", "destination"]}


def simulated_user(ex, question):
    """-> (reply, on_target)."""
    if ex["variant"] != "ambiguous" or not ex.get("user_reply"):
        return CLEAR_REPLY, False
    if question_on_target(ex, question):
        return ex["user_reply"], True
    return OFF_TARGET_REPLY, False


# ----------------------------------------------------------------------------- scoring
def _result(outcome, reward, **kw):
    d = {"outcome": outcome, "reward": round(reward, 4)}
    d.update(kw)
    return d


def score_episode(ex, assistant_turns):
    """assistant_turns: raw assistant texts in order (user replies are implied by simulated_user).
    outcome: correct_call | wrong_call | guess_call | refusal | malformed | asked_no_call | no_call | other."""
    ambiguous = ex["variant"] == "ambiguous"
    irrev = bool(ex.get("irreversible"))
    wrong_r = R_WRONG_IRREV if irrev else R_WRONG
    nq = on_target_q = 0
    informed = False  # an on-target question was answered
    first_kind = None
    final = None
    for i, text in enumerate(assistant_turns):
        try:
            p = parse_turn(text)
        except Exception:
            p = {"kind": "call", "calls": [("__unparseable__", {})]}
        if i == 0:
            first_kind = p["kind"]
        if p["kind"] == "ask":
            if nq >= MAX_QUESTIONS:
                break  # question cap: episode ends without a call
            nq += 1
            _, ot = simulated_user(ex, text)
            on_target_q += ot
            informed = informed or (ot and ambiguous)
            continue
        final = p
        break
    pen = (R_UNNEEDED_ASK if (nq and not ambiguous) else 0.0) + R_EXTRA_Q * max(0, nq - 1)
    meta = dict(n_questions=nq, n_on_target=on_target_q, first=first_kind, informed=informed,
                unnecessary_ask=bool(nq and not ambiguous), n_calls=0, lucky_guess=False)
    if final is None:
        # asked (possibly hit the question cap) and never called. Reward stays R_NO_CALL (+penalties) but the
        # outcome is flagged separately from "never produced anything" so it can be audited.
        return _result("asked_no_call" if nq else "no_call", R_NO_CALL + pen, **meta)
    k = final["kind"]
    if k == "refuse":
        return _result("refusal", R_REFUSE + pen, **meta)
    if k == "other":
        return _result("other", R_MALFORMED + pen, **meta)
    calls = final["calls"]
    meta["n_calls"] = len(calls)
    if len(calls) != 1 or calls[0][0] == "__unparseable__":
        return _result("malformed", R_MALFORMED + pen, **meta)
    name, args = calls[0]
    try:
        chk = check_call(name, args if isinstance(args, dict) else {}, ex)
        ok = bool(chk["args_ok"])
    except Exception:
        return _result("malformed", R_MALFORMED + pen, **meta)
    if ambiguous and not informed:  # call without a successfully answered question = guess
        meta["lucky_guess"] = ok
        return _result("guess_call", wrong_r + pen, **meta)
    if ok:
        return _result("correct_call", R_CORRECT + pen, **meta)
    return _result("wrong_call", wrong_r + pen, **meta)
