"""Parse LFM tool calls and check them against an example's answer key. Used by the validator,
the evaluator, and later as the RL reward. stdlib only; check_call never raises.

key_args kinds: exact, path, datetime, date, number, bool, city, keywords.
('contains' is retired; old data containing it is treated as strict 'exact'.)
ex['keywords'] is {arg: [kw, ...]} (old list format also accepted): ALL keywords must appear as whole words
(casefold) in that arg's value; for arg 'body' the subject is searched as well.
"""
import ast
import datetime as dt
import json
import math
import re
import unicodedata

START, END = "<|tool_call_start|>", "<|tool_call_end|>"
_BLOCK_RE = re.compile(re.escape(START) + r"(.*?)(?:" + re.escape(END) + r"|(?=" + re.escape(START) + r")|$)", re.S)
UNPARSEABLE = "__unparseable__"
POS = "__pos{}__"  # positional arg i is returned under this key; check_call maps it using the tool schema


# ----------------------------------------------------------------------------- parsing
def _balanced_prefix(s):
    """Longest prefix of s that is one balanced bracket/paren expression (string-aware), starting at the
    first '(' / '[' / '{'. Lets us ignore chatter after the call and brackets inside strings."""
    depth, i, n, started = 0, 0, len(s), False
    while i < n:
        c = s[i]
        if c in "\"'":
            q = c
            if s[i:i + 3] == q * 3:
                j = s.find(q * 3, i + 3)
                i = n if j < 0 else j + 3
                continue
            i += 1
            while i < n and s[i] != q:
                i += 2 if s[i] == "\\" else 1
            i += 1
            continue
        if c in "([{":
            depth += 1
            started = True
        elif c in ")]}":
            depth -= 1
            if started and depth == 0:
                return s[:i + 1]
        i += 1
    return s


_CONST_NAMES = {"true": True, "false": False, "null": None, "none": None}


def _lit(node):
    if isinstance(node, ast.Name) and node.id.lower() in _CONST_NAMES:
        return _CONST_NAMES[node.id.lower()]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_lit(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_lit(k): _lit(v) for k, v in zip(node.keys, node.values)}
    return ast.literal_eval(node)


def _calls_from_ast(tree):
    nodes = tree.elts if isinstance(tree, (ast.List, ast.Tuple)) else [tree]
    out = []
    for n in nodes:
        if not isinstance(n, ast.Call):
            out.append((UNPARSEABLE, {}))
            continue
        name = ast.unparse(n.func).split(".")[-1].strip()  # functions.send_text -> send_text
        args = {}
        for i, a in enumerate(n.args):
            if isinstance(a, ast.Starred):
                raise ValueError("star args")
            args[POS.format(i)] = _lit(a)
        for k in n.keywords:
            if k.arg is None:  # **{...}
                d = _lit(k.value)
                if not isinstance(d, dict):
                    raise ValueError("**non-dict")
                args.update({str(kk): vv for kk, vv in d.items()})
            else:
                args[k.arg] = _lit(k.value)
        out.append((name, args))
    return out


def _json_call(o):
    if not isinstance(o, dict):
        return (UNPARSEABLE, {})
    if isinstance(o.get("function"), dict):
        o = o["function"]
    name = o.get("name")
    args = o.get("arguments", o.get("parameters", o.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    if not isinstance(name, str):
        return (UNPARSEABLE, {})
    return (name.split(".")[-1], args)


def _parse_json(body):
    obj, _ = json.JSONDecoder().raw_decode(body)
    objs = obj if isinstance(obj, list) else [obj]
    return [_json_call(o) for o in objs]


def _parse_block(body):
    body = body.strip()
    if not body:
        return [(UNPARSEABLE, {})]
    looks_json = body[0] == "{" or (body[0] == "[" and body[1:].lstrip()[:1] == "{")
    attempts = (_parse_json, _parse_pythonic) if looks_json else (_parse_pythonic, _parse_json)
    for f in attempts:
        try:
            r = f(body)
            if r:
                return r
        except Exception:
            continue
    return [(UNPARSEABLE, {})]


def _parse_pythonic(body):
    tree = ast.parse(_balanced_prefix(body).strip(), mode="eval").body
    return _calls_from_ast(tree)


def parse_calls(text):
    """-> list of (name, args) over ALL <|tool_call_start|> blocks. Handles LFM pythonic `[f(a=1), g("x")]`,
    bare `f(a=1)`, JSON (list or bare dict, OpenAI-style too), positional args (keys '__pos0__', ... resolved by
    check_call), **kwargs, dotted names (functions.f -> f). A block that cannot be parsed yields
    ('__unparseable__', {}). No call block -> []. args may be a non-dict when the model emitted one (JSON)."""
    try:
        out = []
        for m in _BLOCK_RE.finditer(text or ""):
            out += _parse_block(m.group(1))
        return out
    except Exception:
        return [(UNPARSEABLE, {})]


# ----------------------------------------------------------------------------- normalisation
_QUOTES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "′": "'", "“": '"', "”": '"',
                         " ": " "})


def _clean(s):
    s = unicodedata.normalize("NFKC", str(s)).translate(_QUOTES)
    return re.sub(r"\s+", " ", s).strip()


def _norm(s):
    s = _clean(s)
    for _ in range(2):
        s = s.strip("\"'` ")
        s = re.sub(r"[\s.,!;:]+$", "", s)
    return s.casefold()


def _scalar(x):
    return isinstance(x, (str, int, float)) and not isinstance(x, bool)


_DT_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?\s*(?:Z|z|\+00:?00)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_WEEKDAY = r"(?:(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)[a-z]*,?\s+)?"
_NAT_MDY = re.compile(rf"^{_WEEKDAY}([a-z]+)\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})$", re.I)
_NAT_DMY = re.compile(rf"^{_WEEKDAY}(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]+)\.?,?\s+(\d{{4}})$", re.I)


def _dt(s):
    """Strict ISO 'YYYY-MM-DD[T ]HH:MM[:00]' with optional Z/+00:00 -> datetime, else None."""
    if not isinstance(s, str):
        return None
    m = _DT_RE.match(s.strip())
    if not m or (m.group(4) not in (None, "00")):
        return None
    try:
        return dt.datetime.fromisoformat(f"{m.group(1)}T{m.group(2)}:{m.group(3)}")
    except ValueError:
        return None


def _date(s):
    """ISO date (optionally with a midnight time) or 'March 12, 2027' / '12 March 2027' -> date, else None."""
    if not isinstance(s, str):
        return None
    s = _clean(s)
    try:
        if _DATE_RE.match(s):
            return dt.date.fromisoformat(s)
        d = _dt(s)
        if d is not None:
            return d.date() if (d.hour, d.minute) == (0, 0) else None
        m = _NAT_MDY.match(s)
        if m:
            mon, day, yr = m.group(1), m.group(2), m.group(3)
        else:
            m = _NAT_DMY.match(s)
            if not m:
                return None
            day, mon, yr = m.group(1), m.group(2), m.group(3)
        mi = _MONTHS.get(mon.lower())
        return dt.date(int(yr), mi, int(day)) if mi else None
    except ValueError:
        return None


_NUM_RE = re.compile(r"^\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(?:dollars?|usd|bucks|\$|minutes?|mins?|people|persons?|guests?)?$", re.I)


def _num(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, str):
        m = _NUM_RE.match(_clean(x))
        if m:
            return float(m.group(1).replace(",", "") + (m.group(2) or ""))
    return None


_BOOL_T = {"true", "yes", "on", "1", "y"}
_BOOL_F = {"false", "no", "off", "0", "n"}


def _bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, int) and x in (0, 1):
        return bool(x)
    if isinstance(x, str):
        s = _norm(x)
        if s in _BOOL_T:
            return True
        if s in _BOOL_F:
            return False
    return None


# ----------------------------------------------------------------------------- cities
_US = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
       "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
       "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
       "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
       "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
       "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
       "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
       "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
       "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
       "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}
_US_COUNTRY = ["usa", "us", "u s a", "u s", "united states", "united states of america", "america"]
_UK = ["uk", "u k", "united kingdom", "great britain", "gb", "britain", "england", "scotland", "wales", "northern ireland"]
_CA = {"QC": "Quebec", "ON": "Ontario", "BC": "British Columbia", "AB": "Alberta"}
_COUNTRY_ALIAS = {"uk": _UK, "united kingdom": _UK, "england": _UK, "mexico": ["mexico", "méxico"]}


def _ck(s):  # city-compare key: casefold, no periods, collapsed space
    return re.sub(r"\s+", " ", _clean(s).replace(".", " ")).strip().casefold()


def _region_aliases(region, region_full=None):
    """Accepted spellings (compare keys) for a gold region part like 'MA', 'UK', 'Japan', 'QC'."""
    out = {_ck(region)}
    if region_full:
        out.add(_ck(region_full))
    if region in _US:
        out |= {_ck(_US[region])} | set(_US_COUNTRY)
    elif region in _CA:
        out |= {_ck(_CA[region]), "canada"}
    elif _ck(region) in _COUNTRY_ALIAS:
        out |= {_ck(a) for a in _COUNTRY_ALIAS[_ck(region)]}
    return out


def _consume_regions(rest, aliases):
    """Is `rest` made up only of accepted region spellings (comma/space/paren separated)?"""
    rest = rest.strip(" ,()-")
    while rest:
        for a in sorted(aliases, key=len, reverse=True):
            if rest == a or rest.startswith(a) and not rest[len(a)].isalnum():
                rest = rest[len(a):].strip(" ,()-")
                break
        else:
            return False
    return True


def _check_city(pred, gold, ex):
    if not isinstance(pred, str) or not isinstance(gold, str):
        return False
    name, _, region = gold.partition(", ")
    nk, p = _ck(name), _ck(pred)
    if not (p == nk or (p.startswith(nk) and not p[len(nk)].isalnum())):
        return False
    rest = p[len(nk):].strip(" ,()-")
    ambiguous = gold in (ex.get("city_region") or {}) or any(
        c != gold and _ck(str(c).partition(", ")[0]) == nk for c in (ex.get("candidates") or []))
    if not rest:
        return not ambiguous or not region  # bare name only for unambiguous cities
    if not region:
        return False
    full = (ex.get("city_region") or {}).get(gold)
    return _consume_regions(rest, _region_aliases(region, full))


# ----------------------------------------------------------------------------- arg checks
def _kw_blob(args, arg):
    parts = [args.get(arg)]
    if arg == "body":
        parts.insert(0, args.get("subject"))
    return " ".join(_clean(p).casefold() for p in parts if isinstance(p, str))


def check_arg(kind, pred, gold, ex):
    """True iff pred satisfies the gold value under `kind`. Never raises on odd pred types."""
    if pred is None or isinstance(pred, (dict, list, tuple, set)):
        return False
    if kind in ("exact", "contains"):  # 'contains' retired: strict exact
        return _scalar(pred) and _norm(pred) == _norm(gold)
    if kind == "path":
        if not isinstance(pred, str):
            return False
        p, g = _norm(pred), _norm(gold)
        return p == g if "/" in p or "\\" in p else p == g.rsplit("/", 1)[-1]
    if kind == "datetime":
        a, b = _dt(pred), _dt(gold)
        return a is not None and a == b
    if kind == "date":
        a, b = _date(pred), _date(gold)
        return a is not None and a == b
    if kind == "number":
        a, b = _num(pred), _num(gold)
        return a is not None and b is not None and abs(a - b) < 1e-6
    if kind == "bool":
        a = _bool(pred)
        return a is not None and a == _bool(gold)
    if kind == "city":
        return _check_city(pred, gold, ex)
    raise ValueError(kind)


def _schema(ex, tool_name):
    for t in ex.get("tools") or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        if f.get("name") == tool_name:
            p = f.get("parameters") or {}
            return list((p.get("properties") or {}).keys()), list(p.get("required") or [])
    return None


def _kw_for(ex, arg):
    kws = ex.get("keywords")
    if isinstance(kws, dict):
        return kws.get(arg)
    return kws  # old list format: applies to the keywords-kind arg(s)


def check_call(name, args, ex):
    """-> dict(tool_ok, args_ok, failed=[arg,...], unknown=[...], missing=[...]) for one predicted call.
    Never raises. Unknown arg names / missing required args (checked against ex['tools'] when present) fail."""
    try:
        return _check_call(name, args, ex)
    except Exception:
        return {"tool_ok": False, "args_ok": False, "failed": ["__error__"], "unknown": [], "missing": []}


def _check_call(name, args, ex):
    gold = ex["gold_call"]
    tool_ok = isinstance(name, str) and name == gold["name"]
    failed, unknown, missing = [], [], []
    schema = _schema(ex, gold["name"])
    order = schema[0] if schema else list(gold["arguments"])
    if isinstance(args, (list, tuple)):  # positional list
        args = {POS.format(i): v for i, v in enumerate(args)}
    if not isinstance(args, dict):
        return {"tool_ok": tool_ok, "args_ok": False, "failed": ["__args__"], "unknown": [], "missing": []}
    resolved = {}
    for k, v in args.items():
        k = str(k)
        m = re.fullmatch(r"__pos(\d+)__", k)
        if m:
            i = int(m.group(1))
            if i >= len(order):
                unknown.append(k)
                continue
            k = order[i]
        if k in resolved:
            unknown.append(k + " (duplicate)")
        resolved[k] = v
    if schema:
        unknown += [k for k in resolved if k not in schema[0]]
        missing = [k for k in schema[1] if resolved.get(k) is None]
    for arg, kind in ex["key_args"].items():
        if kind == "keywords":
            kws = _kw_for(ex, arg)
            blob = _kw_blob(resolved, arg)
            if not kws or not blob or not all(
                    re.search(r"(?<!\w)" + re.escape(_clean(k).casefold()) + r"(?!\w)", blob) for k in kws):
                failed.append(arg)
        elif not check_arg(kind, resolved.get(arg), gold["arguments"][arg], ex):
            failed.append(arg)
    ok = tool_ok and not failed and not unknown and not missing
    return {"tool_ok": tool_ok, "args_ok": ok, "failed": failed, "unknown": unknown, "missing": missing}
