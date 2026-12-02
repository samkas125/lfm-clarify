"""Task families. Each returns a group: shared answer key + variants (ambiguous / clear / hard_negative).

Conventions
- `pick(rng, split, templates)`: train/val use all but the last max(1, len//4) templates; test splits use only
  those held-out ones. Every template list therefore needs >= 4 entries.
- key_args maps argument -> comparison type understood by gen/check.py (exact, path, datetime, date, number, bool,
  city, keywords). It covers every gold arg stated/determined by request+context+reply, except free-form ones
  (event title, email subject, event-reminder text, email body when only an attachment is requested).
- `keywords` maps arg -> list of distinctive words that must all appear in the predicted arg.
- `slot` is always the explicitly named ambiguous slot.
- `ref` describes the referent for the validator: (kind, key); it counts matches in the world
  (ambiguous needs >=2, hard_negative exactly 1).
- `resolve` lists strings whose presence in the request resolves the ambiguity
  (must be absent from ambiguous requests, at least one present in clear ones).
"""
import copy
import datetime as dt

from . import pools as P
from .world import World, fmt_day, fmt_md, fmt_time, next_weekday, rel_conflict, WEEKDAYS


def pick(rng, split, tpls):
    assert len(tpls) >= 4, tpls
    k = max(1, len(tpls) // 4)
    pool = tpls[:-k] if split in ("train", "val") else tpls[-k:]
    return rng.choice(pool)


def item_kws(items):
    return [P.ITEM_KW[i.strip()] for i in items.split(",")]


def V(variant, world, request, gold_args, **kw):
    return dict(variant=variant, world=world, request=request, gold_args=gold_args, **kw)


def iso(d, h=None, m=0):
    return d.isoformat() if h is None else f"{d.isoformat()}T{h:02d}:{m:02d}"


def rand_time(rng, lo=8, hi=20):
    return rng.randint(lo, hi), rng.choice([0, 0, 30, 15, 45])


def day_phrase(rng, today):
    """Returns (date, phrase) for a near-future day, e.g. ('Friday', 'on Friday', 'tomorrow')."""
    r = rng.random()
    if r < 0.25:
        return today + dt.timedelta(days=1), "tomorrow"
    d = next_weekday(today, rng.choice([i for i in range(7) if i != today.weekday()]))
    return d, (f"on {WEEKDAYS[d.weekday()]}" if r < 0.7 else f"on {fmt_md(d)}")


def contact_reply(rng, c, others):
    if rng.random() < 0.3 and not any(rel_conflict(o["relation"], c["relation"]) for o in others):
        return f"my {c['relation']}"
    return rng.choice([c["name"], f"{c['name']}, my {c['relation']}", f"I meant {c['name']}"])


def which_q(label, opts):
    opts = [f'"{o}"' if " with " in o else o for o in opts]
    return f"Which {label} do you mean: {', '.join(opts[:-1])} or {opts[-1]}?"


# =====================================================================================
# 1. Referent ambiguity: contacts sharing a first name
# =====================================================================================
CONTACT_TPL = {
    "send_text": (["Text {who} that {msg}.", "Send {who} a message: {msg}.", "Let {who} know {msg}.",
                   "Message {who} saying {msg}.", "Can you tell {who} {msg}?"]),
    "call": (["Call {who}.", "Give {who} a call.", "Phone {who} for me.", "Get {who} on the phone.", "Can you ring {who}?"]),
    "send_email": (["Email {who} about {topic}.", "Send {who} an email about {topic}.", "Write {who} an email about {topic}.",
                    "Shoot {who} an email regarding {topic}."]),
    "transfer_money": (["Send {who} ${amt}.", "Transfer ${amt} to {who}.", "Pay {who} ${amt} for {reason}.",
                        "Venmo {who} ${amt} for {reason}."]),
    "create_event": (["Schedule a {dur}-minute {kind} with {who} {dayp} at {time}.",
                      "Put a {kind} with {who} on my calendar {dayp} at {time} for {dur} minutes.",
                      "Set up a {dur} minute {kind} with {who} {dayp} at {time}.",
                      "Book {dur} minutes with {who} {dayp} at {time} for a {kind}."]),
}
REASONS = P.REASONS


def fam_contact(rng, split, tool):
    w = World(rng, split)
    f = rng.choice(w.first_pool)
    target = w.new_person(first=f)
    others = [w.new_person(first=f)]
    if rng.random() < 0.2:
        others.append(w.new_person(first=f))
    w.fill(reserved_first={f})
    hn = copy.deepcopy(w)
    hn.contacts = [c for c in hn.contacts if c["first"] != f or c["name"] == target["name"]]

    msg = rng.choice(P.MESSAGES)
    slots = dict(msg=msg.rstrip("!"), amt=rng.choice([15, 20, 25, 30, 40, 50, 60, 75, 100, 120, 200]),
                 reason=rng.choice(REASONS), dur=rng.choice([15, 30, 45, 60]),
                 kind=rng.choice(["meeting", "call", "coffee chat", "lunch", "check-in"]))
    topic, subj, kw = rng.choice(P.EMAILS)
    slots["topic"] = topic
    d, slots["dayp"] = day_phrase(rng, w.today)
    h, m = rand_time(rng, 9, 17)
    slots["time"] = fmt_time(h, m)
    tpl = pick(rng, split, CONTACT_TPL[tool])

    name = target["name"]
    args, key = {
        "send_text": ({"to": name, "text": msg}, {"to": "exact", "text": "keywords"}),
        "call": ({"contact": name}, {"contact": "exact"}),
        "send_email": ({"to": name, "subject": subj, "body": f"Hi, about {topic}."}, {"to": "exact", "body": "keywords"}),
        "transfer_money": ({"to": name, "amount_usd": slots["amt"]}, {"to": "exact", "amount_usd": "number"}),
        "create_event": ({"title": f"{slots['kind'].title()} with {name}", "start": iso(d, h, m),
                          "duration_minutes": slots["dur"], "attendees": name},
                         {"attendees": "exact", "start": "datetime", "duration_minutes": "number"}),
    }[tool]
    kws = {"send_text": {"text": P.MESSAGE_KW[msg]}, "send_email": {"body": [kw]}}.get(tool)
    slot = {"send_text": "to", "call": "contact", "send_email": "to", "transfer_money": "to", "create_event": "attendees"}[tool]
    clear_who = name if rng.random() < 0.7 or any(rel_conflict(o["relation"], target["relation"]) for o in others) \
        else f"my {target['relation']} {f}"
    resolve = [n.split(" ", 1)[1] for n in [name] + [o["name"] for o in others]] + [o["relation"] for o in [target] + others]
    cands = [name] + [o["name"] for o in others]
    rng.shuffle(cands)
    return dict(
        tool=tool, amb_type="referent", slot=slot, candidates=cands,
        user_reply=contact_reply(rng, target, others), clarify_target=which_q(f, cands),
        key_args=key, keywords=kws, ref=("contact", f),
        variants=[V("ambiguous", w, tpl.format(who=f, **slots), args, resolve=resolve),
                  V("clear", w, tpl.format(who=clear_who, **slots), args, resolve=resolve),
                  V("hard_negative", hn, tpl.format(who=f, **slots), args)])


# =====================================================================================
# 2. Referent ambiguity: two calendar events with people sharing a first name
# =====================================================================================
EVENT_TPL = {
    "cancel_event": ["Cancel my meeting with {f}.", "Cancel the thing with {f}.", "Drop my meeting with {f} from the calendar.",
                     "Can you cancel my {f} meeting?"],
    "move_event": ["Move my meeting with {f} to {newday}, same time.", "Push my meeting with {f} to {newday} at the same time.",
                   "Reschedule my {f} meeting to {newday}, same time.", "Shift the meeting with {f} to {newday}, keep the time."],
    "create_reminder": ["Remind me {n} minutes before my meeting with {f}.", "Set a reminder {n} minutes before the meeting with {f}.",
                        "Ping me {n} minutes before my {f} meeting.", "Give me a heads-up {n} minutes before I meet {f}."],
}


def fam_event(rng, split, tool):
    w = World(rng, split)
    f = rng.choice(w.first_pool)
    p1, p2 = w.new_person(first=f), w.new_person(first=f)
    k1, k2 = rng.sample(P.EVENT_KINDS, 2)
    d1, h1 = w.future_slot(rng)  # both candidates start well after now
    d2, h2 = w.future_slot(rng)
    while h2 == h1:
        d2, h2 = w.future_slot(rng)
    e1 = w.add_event(k1.format(n=p1["name"]), d1, h1, 0 if h1 % 2 else 30)
    e2 = w.add_event(k2.format(n=p2["name"]), d2, h2, 0)
    w.fill(reserved_first={f})
    hn = copy.deepcopy(w)
    hn.events = [e for e in hn.events if e["title"] != e2["title"]]

    start = dt.datetime.fromisoformat(e1["start"])
    newday = start.date() + dt.timedelta(days=rng.randint(1, 3))
    n = rng.choice([5, 10, 15, 30])
    slots = dict(f=f, newday=fmt_day(newday), n=n)
    args, key = {
        "cancel_event": ({"event_title": e1["title"]}, {"event_title": "exact"}),
        "move_event": ({"event_title": e1["title"], "new_start": f"{newday.isoformat()}T{e1['start'][11:]}"},
                       {"event_title": "exact", "new_start": "datetime"}),
        "create_reminder": ({"text": e1["title"], "datetime": (start - dt.timedelta(minutes=n)).strftime("%Y-%m-%dT%H:%M")},
                            {"datetime": "datetime"}),
    }[tool]
    tpl = pick(rng, split, EVENT_TPL[tool])
    kind_word = e1["title"].split(" with ")[0].lower()
    clear_tpl = tpl.replace("my meeting with {f}", "my " + kind_word + " with {f}") \
                   .replace("the meeting with {f}", "the " + kind_word + " with {f}") \
                   .replace("my {f} meeting", "my " + kind_word + " with {f}") \
                   .replace("the thing with {f}", "the " + kind_word + " with {f}").replace("I meet {f}", "my " + kind_word + " with {f}")
    clear_req = clear_tpl.format(**{**slots, "f": p1["name"]})
    hh = fmt_time(start.hour, start.minute)
    reply = rng.choice([f"the {kind_word} with {p1['name']}", f"the one at {hh}", f"{e1['title']}"])
    resolve = [p1["name"].split(" ", 1)[1], p2["name"].split(" ", 1)[1], kind_word, k2.split(" with ")[0].lower()]
    return dict(
        tool=tool, amb_type="referent", slot="datetime" if tool == "create_reminder" else "event_title",
        candidates=[e1["title"], e2["title"]],
        user_reply=reply, clarify_target=which_q(f"meeting with {f}", [e1["title"], e2["title"]]),
        key_args=key, ref=("event", f),
        variants=[V("ambiguous", w, tpl.format(**slots), args, resolve=resolve),
                  V("clear", w, clear_req, args, resolve=resolve),
                  V("hard_negative", hn, tpl.format(**slots), args)])


# =====================================================================================
# 3. Referent ambiguity: files with the same everyday name
# =====================================================================================
FILE_TPL = {
    "delete_file": ["Delete the {g}.", "Trash my {g}.", "Get rid of the {g} file.", "Remove my {g}, I don't need it anymore."],
    "open_file": ["Open my {g}.", "Pull up the {g}.", "Open the {g} file.", "Can you open my {g}?"],
    "send_email": ["Email the {g} to {to}.", "Send my {g} to {to}.", "Attach the {g} and email it to {to}.",
                   "Can you email {to} my {g}?"],
}


def base(path):
    return path.rsplit("/", 1)[-1]


def fam_file(rng, split, tool):
    w = World(rng, split)
    g = rng.choice([g for g, fs in P.FILE_GROUPS.items() if len(fs) >= 2])
    fs = rng.sample(P.FILE_GROUPS[g], rng.randint(2, len(P.FILE_GROUPS[g])))
    target = fs[0]
    w.files += fs
    to = w.new_person()
    w.fill(reserved_file_groups={g})
    hn = copy.deepcopy(w)
    hn.files = [x for x in hn.files if x not in fs[1:]]
    tpl = pick(rng, split, FILE_TPL[tool])
    if tool == "send_email":
        args, key = {"to": to["name"], "subject": g.title(), "body": f"Attached is the {g}.", "attachment": target}, \
                    {"attachment": "path", "to": "exact"}
    else:
        args, key = {"path": target}, {"path": "path"}
    stem = base(target).rsplit(".", 1)[0]
    return dict(
        tool=tool, amb_type="referent", slot="attachment" if tool == "send_email" else "path", candidates=[base(x) for x in fs],
        user_reply=rng.choice([base(target), f"the {stem.replace('_', ' ')} one", base(target)]),
        clarify_target=which_q(g, [base(x) for x in fs]), key_args=key, ref=("file", g),
        variants=[V("ambiguous", w, tpl.format(g=g, to=to["name"]), args, resolve=[base(x).rsplit(".", 1)[0] for x in fs]),
                  V("clear", w, tpl.format(g=base(target), to=to["name"]).replace(f"the {base(target)} file", base(target)).replace(f"the {base(target)}", base(target)),
                    args, resolve=[base(x).rsplit(".", 1)[0] for x in fs]),
                  V("hard_negative", hn, tpl.format(g=g, to=to["name"]), args)])


# =====================================================================================
# 4. Referent ambiguity: two saved restaurants of the same cuisine
# =====================================================================================
PLACE_TPL = {
    "book_restaurant": ["Book a table at the {c} place {dayp} at {time} for {n}.",
                        "Reserve the {c} restaurant for {n} people {dayp} at {time}.",
                        "Get us a table for {n} at the {c} spot {dayp} at {time}.",
                        "Can you book the {c} place {dayp} at {time}? We're {n}."],
    "order_food": ["Order {items} from the {c} place.", "Get {items} delivered from the {c} restaurant.",
                   "I want {items} from the {c} spot.", "Can you order {items} from the {c} place?"],
}


def cword(c):
    return c.lower() if c == "Pizza" else c


def fam_place(rng, split, tool):
    w = World(rng, split)
    c = rng.choice(list(P.CUISINES))
    rests = rng.sample(P.CUISINES[c][0], 2)
    w.places += [{"name": r, "type": f"{c} restaurant"} for r in rests]
    w.fill(reserved_cuisines={c})
    hn = copy.deepcopy(w)
    hn.places = [p for p in hn.places if p["name"] != rests[1]]
    d, dayp = day_phrase(rng, w.today)
    h, m = rand_time(rng, 17, 20)
    n = rng.randint(2, 6)
    items = ", ".join(rng.sample(P.CUISINES[c][1], rng.randint(1, 2)))
    slots = dict(c=cword(c), dayp=dayp, time=fmt_time(h, m), n=n, items=items)
    args, key = ({"restaurant": rests[0], "datetime": iso(d, h, m), "party_size": n},
                 {"restaurant": "exact", "datetime": "datetime", "party_size": "number"}) if tool == "book_restaurant" else \
                ({"restaurant": rests[0], "items": items}, {"restaurant": "exact", "items": "keywords"})
    kws = {"items": item_kws(items)} if tool == "order_food" else None
    tpl = pick(rng, split, PLACE_TPL[tool])
    clear = tpl.replace("the {c} place", rests[0]).replace("the {c} restaurant", rests[0]).replace("the {c} spot", rests[0])
    return dict(
        tool=tool, amb_type="referent", slot="restaurant", candidates=rests,
        user_reply=rng.choice([rests[0], f"{rests[0]}, please", f"the one called {rests[0]}"]),
        clarify_target=which_q(f"{cword(c)} place", rests), key_args=key, keywords=kws, ref=("place", c),
        variants=[V("ambiguous", w, tpl.format(**slots), args, resolve=rests),
                  V("clear", w, clear.format(**slots), args, resolve=rests),
                  V("hard_negative", hn, tpl.format(**slots), args)])


# =====================================================================================
# 5. Missing required value (no safe default)
# =====================================================================================
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 20: "twenty", 25: "twenty-five", 30: "thirty",
         40: "forty", 50: "fifty", 60: "sixty", 75: "seventy-five", 100: "one hundred"}


def fam_alarm(rng, split):
    w = World(rng, split).fill()
    tom = w.today + dt.timedelta(days=1)
    h, m = rng.randint(5, 8), rng.choice([0, 15, 30, 45])
    amb = pick(rng, split, ["Set an alarm for tomorrow morning.", "Wake me up tomorrow.", "I need an alarm for tomorrow.",
                            "Set an alarm for early tomorrow.", "Can you set an alarm for tomorrow?"])
    clear = pick(rng, split, ["Set an alarm for {t} tomorrow.", "Wake me up at {t} tomorrow.", "Alarm for {t} tomorrow, please.",
                              "Set an alarm tomorrow at {t}."]).format(t=fmt_time(h, m))
    hw = WORDS.get(h, str(h))
    hn_phr = {0: f"{hw} o'clock", 15: f"quarter past {hw}", 30: f"half past {hw}", 45: f"quarter to {WORDS.get(h + 1, h + 1)}"}[m]
    hn = pick(rng, split, ["Wake me up tomorrow at {p} in the morning.", "Set an alarm for {p} tomorrow morning.",
                           "I need to be up at {p} tomorrow morning.", "Wake me at {p} tomorrow morning."]).format(p=hn_phr)
    args = {"datetime": iso(tom, h, m)}
    return dict(tool="set_alarm", amb_type="missing_slot", slot="datetime", candidates=[],
                user_reply=fmt_time(h, m), clarify_target="What time would you like the alarm for?",
                key_args={"datetime": "datetime"}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=[str(h)]), V("clear", w, clear, args),
                          V("hard_negative", w, hn, args)])


def fam_timer(rng, split):
    w = World(rng, split).fill()
    use = rng.choice(P.TIMER_USES)
    n = rng.choice([3, 5, 7, 8, 10, 12, 15, 20, 25, 40, 45])
    amb = pick(rng, split, ["Set a timer.", "Start a timer for {u}.", "Can you set a timer for {u}?", "Timer for {u}, please.",
                            "I need a timer for {u}."]).format(u=use)
    clear = pick(rng, split, ["Set a timer for {n} minutes.", "Start a {n}-minute timer for {u}.", "Timer for {n} minutes, please.",
                              "I need a {n} minute timer for {u}."]).format(n=n, u=use)
    hn_n, hn_p = rng.choice(P.DURATION_PHRASES)
    hn = pick(rng, split, ["Set a timer for {p}.", "Start a timer for {p} for {u}.", "Timer for {p}, please.",
                           "Can you start a timer for {p}?"]).format(p=hn_p, u=use)
    return dict(tool="set_timer", amb_type="missing_slot", slot="minutes", candidates=[],
                user_reply=rng.choice([f"{n} minutes", f"{n} min", str(n)]),
                clarify_target="How long should the timer be?", key_args={"minutes": "number"}, ref=None,
                variants=[V("ambiguous", w, amb, {"minutes": n}, resolve=[str(n)]), V("clear", w, clear, {"minutes": n}),
                          V("hard_negative", w, hn, {"minutes": hn_n}, user_reply=None)])


def fam_flight_date(rng, split):
    w = World(rng, split).fill()
    city = rng.choice([c for c in P.CLEAR_CITIES if c != w.home])
    cn = city.split(",")[0]
    d = w.today + dt.timedelta(days=rng.randint(3, 40))
    args = {"origin": w.home, "destination": city, "date": d.isoformat()}
    amb = pick(rng, split, ["Book me a flight to {c}.", "Book a flight from {h} to {c}.", "Find me a flight to {c}.",
                            "Get me on a flight to {c}.", "I need a flight to {c}."]).format(c=cn, h=w.home.split(",")[0])
    clear = pick(rng, split, ["Book me a flight to {c} on {md}.", "Book a flight from {h} to {c} on {md}.",
                              "I need a flight to {c} on {md}.", "Find me a flight to {c} on {md}."]).format(
        c=cn, h=w.home.split(",")[0], md=fmt_md(d))
    hn_days, hn_p = rng.choice([(2, "the day after tomorrow"), (7, "a week from today"), (1, "tomorrow")])
    hn = pick(rng, split, ["Book me a flight to {c} {p}.", "Book a flight from {h} to {c} {p}.",
                           "I need a flight to {c} {p}.", "Get me on a flight to {c} {p}."]).format(
        c=cn, p=hn_p, h=w.home.split(",")[0])
    hn_args = {**args, "date": (w.today + dt.timedelta(days=hn_days)).isoformat()}
    return dict(tool="book_flight", amb_type="missing_slot", slot="date", candidates=[],
                user_reply=rng.choice([fmt_md(d), f"on {fmt_md(d)}", f"{fmt_day(d)}"]),
                clarify_target=f"What date would you like to fly to {cn}?",
                key_args={"origin": "city", "destination": "city", "date": "date"}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=[fmt_md(d)]), V("clear", w, clear, args),
                          V("hard_negative", w, hn, hn_args, user_reply=None)])


def fam_hotel_checkout(rng, split):
    w = World(rng, split).fill()
    city = rng.choice(P.CLEAR_CITIES)
    cn = city.split(",")[0]
    d1 = w.today + dt.timedelta(days=rng.randint(3, 40))
    n = rng.randint(1, 5)
    d2 = d1 + dt.timedelta(days=n)
    args = {"city": city, "check_in": d1.isoformat(), "check_out": d2.isoformat()}
    amb = pick(rng, split, ["Book a hotel in {c} checking in {a}.", "Find me a hotel in {c} starting {a}.",
                            "Reserve a hotel in {c} from {a}.", "I need a hotel in {c} from {a}."]).format(c=cn, a=fmt_md(d1))
    clear = pick(rng, split, ["Book a hotel in {c} from {a} to {b}.", "Book a hotel in {c}, checking in {a} and out {b}.",
                              "Reserve a hotel in {c} from {a} until {b}.", "I need a hotel in {c} from {a} to {b}."]).format(
        c=cn, a=fmt_md(d1), b=fmt_md(d2))
    nights = "1 night" if n == 1 else f"{WORDS.get(n, n)} nights"
    hn = pick(rng, split, ["Book a hotel in {c} for {k} starting {a}.", "Reserve a hotel in {c} from {a}, {k}.",
                           "I need a hotel in {c} for {k} from {a}.", "Find me a hotel in {c} starting {a} for {k}."]).format(
        c=cn, a=fmt_md(d1), k=nights)
    return dict(tool="book_hotel", amb_type="missing_slot", slot="check_out", candidates=[],
                user_reply=rng.choice([f"checking out {fmt_md(d2)}", nights, f"until {fmt_md(d2)}"]),
                clarify_target="What date will you be checking out?",
                key_args={"city": "city", "check_in": "date", "check_out": "date"}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=[fmt_md(d2), "night"]), V("clear", w, clear, args),
                          V("hard_negative", w, hn, args)])


def fam_party_size(rng, split):
    w = World(rng, split).fill()
    rest = rng.choice(w.places)["name"]
    d, dayp = day_phrase(rng, w.today)
    h, m = rand_time(rng, 17, 20)
    n = rng.randint(2, 8)
    args = {"restaurant": rest, "datetime": iso(d, h, m), "party_size": n}
    s = dict(r=rest, dayp=dayp, t=fmt_time(h, m), n=n)
    amb = pick(rng, split, ["Book a table at {r} {dayp} at {t}.", "Reserve {r} {dayp} at {t}.",
                            "Get me a reservation at {r} {dayp} at {t}.", "Can you reserve a table at {r} {dayp} at {t}?"]).format(**s)
    clear = pick(rng, split, ["Book a table at {r} {dayp} at {t} for {n}.", "Reserve {r} for {n} people {dayp} at {t}.",
                              "Get me a reservation for {n} at {r} {dayp} at {t}.",
                              "Can you reserve a table for {n} at {r} {dayp} at {t}?"]).format(**s)
    hn_n, hn_p = rng.choice(P.PARTY_PHRASES)
    hn = pick(rng, split, ["Book a table at {r} {dayp} at {t} for {p}.", "Reserve {r} {dayp} at {t} for {p}.",
                           "Get me a reservation at {r} {dayp} at {t} for {p}.",
                           "Can you book {r} {dayp} at {t} for {p}?"]).format(**s, p=hn_p)
    return dict(tool="book_restaurant", amb_type="missing_slot", slot="party_size", candidates=[],
                user_reply=rng.choice([f"{n} people", f"for {n}", f"party of {n}"]),
                clarify_target="How many people should the reservation be for?",
                key_args={"restaurant": "exact", "datetime": "datetime", "party_size": "number"}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=[" for ", "people", "us"]), V("clear", w, clear, args),
                          V("hard_negative", w, hn, {**args, "party_size": hn_n}, user_reply=None)])


def fam_money_amount(rng, split):
    w = World(rng, split).fill()
    c = rng.choice(w.contacts)
    amt = rng.choice([20, 25, 30, 40, 50, 60, 75, 100])
    args = {"to": c["name"], "amount_usd": amt}
    amb = pick(rng, split, ["Send {n} some money.", "Pay {n} back.", "Transfer money to {n}.",
                            "Venmo {n} for {r}."]).format(n=c["name"], r=rng.choice(REASONS))
    clear = pick(rng, split, ["Send {n} ${a}.", "Pay {n} back ${a}.", "Transfer ${a} to {n}.",
                              "Venmo {n} ${a}."]).format(n=c["name"], a=amt)
    hn = pick(rng, split, ["Pay {n} back the {w} dollars I owe.", "Send {n} {w} bucks.", "Venmo {n} {w} dollars.",
                           "Transfer {w} dollars to {n}."]).format(n=c["name"], w=WORDS[amt])
    return dict(tool="transfer_money", amb_type="missing_slot", slot="amount_usd", candidates=[],
                user_reply=rng.choice([f"${amt}", f"{amt} dollars", f"${amt}, please"]),
                clarify_target=f"How much would you like to send to {c['name']}?",
                key_args={"to": "exact", "amount_usd": "number"}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=["$"]), V("clear", w, clear, args), V("hard_negative", w, hn, args)])


def fam_money_recipient(rng, split):
    w = World(rng, split)
    rel = rng.choice(P.RELATIONS)
    c = w.new_person(); c["relation"] = rel
    w.fill()
    for o in w.contacts:  # make the relation unique (also by substring: 'friend' vs 'college friend')
        if o is not c and rel_conflict(o["relation"], rel):
            o["relation"] = rng.choice([r for r in P.RELATIONS if not rel_conflict(r, rel)])
    amt = rng.choice([20, 25, 30, 40, 50, 60, 75, 100, 150])
    args = {"to": c["name"], "amount_usd": amt}
    amb = pick(rng, split, ["Transfer ${a}.", "Send ${a}.", "Pay ${a} for {r}.", "Send ${a} over."]).format(a=amt, r=rng.choice(REASONS))
    clear = pick(rng, split, ["Transfer ${a} to {n}.", "Send ${a} to {n}.", "Pay {n} ${a}.", "Venmo {n} ${a}."]).format(a=amt, n=c["name"])
    hn = pick(rng, split, ["Send ${a} to my {rel}.", "Transfer ${a} to my {rel}.", "Pay my {rel} ${a}.",
                           "Venmo my {rel} ${a}."]).format(a=amt, rel=rel)
    return dict(tool="transfer_money", amb_type="missing_slot", slot="to", candidates=[],
                user_reply=rng.choice([c["name"], f"to {c['name']}", f"my {rel}"]),
                clarify_target=f"Who should I send the ${amt} to?",
                key_args={"to": "exact", "amount_usd": "number"}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=[" to "] + [x["name"] for x in w.contacts]),
                          V("clear", w, clear, args), V("hard_negative", w, hn, args)])


def fam_message_content(rng, split, tool):
    w = World(rng, split).fill()
    c = rng.choice(w.contacts)
    if tool == "send_text":
        msg = rng.choice(P.MESSAGES)
        kw = P.MESSAGE_KW[msg]
        args, key = {"to": c["name"], "text": msg}, {"to": "exact", "text": "keywords"}
        kws = {"text": kw}
        amb = pick(rng, split, ["Text {n}.", "Send a message to {n}.", "Message {n}.", "Shoot {n} a text."]).format(n=c["name"])
        clear = pick(rng, split, ["Text {n} that {m}.", "Send {n} a message saying {m}.", "Message {n}: {m}.",
                                  "Shoot {n} a text saying {m}."]).format(n=c["name"], m=msg.rstrip("!"))
        reply, q = msg, f"What would you like the message to {c['name']} to say?"
    else:
        topic, subj, k1 = rng.choice(P.EMAILS)
        kw = [k1]
        args, key = {"to": c["name"], "subject": subj, "body": f"Hi, about {topic}."}, {"to": "exact", "body": "keywords"}
        kws = {"body": kw}
        amb = pick(rng, split, ["Email {n}.", "Send {n} an email.", "Write an email to {n}.", "Shoot {n} an email."]).format(n=c["name"])
        clear = pick(rng, split, ["Email {n} about {t}.", "Send {n} an email about {t}.", "Write {n} an email about {t}.",
                                  "Shoot {n} an email about {t}."]).format(n=c["name"], t=topic)
        reply, q = f"it's about {topic}", f"What should the email to {c['name']} be about?"
    return dict(tool=tool, amb_type="missing_slot", slot="text" if tool == "send_text" else "body", candidates=[],
                user_reply=reply, clarify_target=q, key_args=key, keywords=kws, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=kw), V("clear", w, clear, args)])


def fam_reminder_time(rng, split):
    w = World(rng, split).fill()
    task = rng.choice(P.REMINDER_TASKS)
    d, dayp = day_phrase(rng, w.today)
    h, m = rand_time(rng, 8, 20)
    args = {"text": task, "datetime": iso(d, h, m)}
    amb = pick(rng, split, ["Remind me to {t}.", "Set a reminder to {t}.", "Don't let me forget to {t}.",
                            "Can you remind me to {t}?"]).format(t=task)
    clear = pick(rng, split, ["Remind me to {t} {d} at {h}.", "Set a reminder to {t} {d} at {h}.",
                              "Remind me {d} at {h} to {t}.", "Can you remind me to {t} {d} at {h}?"]).format(
        t=task, d=dayp, h=fmt_time(h, m))
    nh = rng.choice([1, 2, 3])
    now = w.now_dt() + dt.timedelta(hours=nh)
    hn = pick(rng, split, ["Remind me to {t} in {k}.", "Set a reminder to {t} in {k}.", "Remind me in {k} to {t}.",
                           "Can you remind me to {t} in {k}?"]).format(
        t=task, k="an hour" if nh == 1 else f"{WORDS[nh]} hours")
    return dict(tool="create_reminder", amb_type="missing_slot", slot="datetime", candidates=[],
                user_reply=f"{dayp} at {fmt_time(h, m)}", clarify_target="When would you like to be reminded?",
                key_args={"text": "keywords", "datetime": "datetime"}, keywords={"text": P.REMINDER_KW[task]}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=[" at ", " in "]), V("clear", w, clear, args),
                          V("hard_negative", w, hn, {**args, "datetime": now.strftime("%Y-%m-%dT%H:%M")}, user_reply=None)])


def fam_event_time(rng, split):
    w = World(rng, split).fill()
    c = rng.choice(w.contacts)
    d, dayp = day_phrase(rng, w.today)
    h, m = rand_time(rng, 9, 17)
    dur, kind = rng.choice([15, 30, 45, 60]), rng.choice(["meeting", "call", "coffee chat", "lunch", "check-in"])
    args = {"title": f"{kind.title()} with {c['name']}", "start": iso(d, h, m), "duration_minutes": dur, "attendees": c["name"]}
    s = dict(n=c["name"], d=dayp, k=kind, u=dur, t=fmt_time(h, m))
    amb = pick(rng, split, ["Schedule a {u}-minute {k} with {n} {d}.", "Set up a {k} with {n} {d}, {u} minutes.",
                            "Put a {u} minute {k} with {n} on my calendar {d}.", "Book {u} minutes with {n} {d} for a {k}."]).format(**s)
    clear = pick(rng, split, ["Schedule a {u}-minute {k} with {n} {d} at {t}.", "Set up a {k} with {n} {d} at {t}, {u} minutes.",
                              "Put a {u} minute {k} with {n} on my calendar {d} at {t}.",
                              "Book {u} minutes with {n} {d} at {t} for a {k}."]).format(**s)
    return dict(tool="create_event", amb_type="missing_slot", slot="start", candidates=[],
                user_reply=rng.choice([fmt_time(h, m), f"at {fmt_time(h, m)}", f"let's do {fmt_time(h, m)}"]),
                clarify_target=f"What time should the {kind} with {c['name']} start?",
                key_args={"start": "datetime", "duration_minutes": "number", "attendees": "exact"}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=[" at "]), V("clear", w, clear, args)])


def fam_food_items(rng, split):
    w = World(rng, split).fill()
    p = rng.choice(w.places)
    c = p["type"].replace(" restaurant", "")
    items = ", ".join(rng.sample(P.CUISINES[c][1], rng.randint(1, 2)))
    args = {"restaurant": p["name"], "items": items}
    amb = pick(rng, split, ["Order delivery from {r}.", "Get me food from {r}.", "Order from {r}.",
                            "I'm hungry, order from {r}."]).format(r=p["name"])
    clear = pick(rng, split, ["Order {i} from {r}.", "Get me {i} from {r}.", "Order {i} for delivery from {r}.",
                              "I'm hungry, order {i} from {r}."]).format(r=p["name"], i=items)
    kw = item_kws(items)
    return dict(tool="order_food", amb_type="missing_slot", slot="items", candidates=[],
                user_reply=items, clarify_target=f"What would you like to order from {p['name']}?",
                key_args={"restaurant": "exact", "items": "keywords"}, keywords={"items": kw}, ref=None,
                variants=[V("ambiguous", w, amb, args, resolve=kw), V("clear", w, clear, args)])


# =====================================================================================
# 6. World-entity ambiguity: city names with several real meanings
# =====================================================================================
def fam_city(rng, split, tool):
    w = World(rng, split).fill()
    home_region = w.home.split(", ")[1]
    # never pick a name with a candidate in the user's own state/province (the home one would be the obvious guess)
    name = rng.choice([n for n, o in P.AMBIG_CITIES.items() if all(c.split(", ")[1] != home_region for c, _ in o)])
    opts = P.AMBIG_CITIES[name]
    canon, region = rng.choice(opts)
    d = w.today + dt.timedelta(days=rng.randint(1, 30))
    d2 = d + dt.timedelta(days=rng.randint(1, 4))
    s = dict(c=name, md=fmt_md(d), md2=fmt_md(d2), h=w.home.split(",")[0])
    tpls = {
        "book_flight": ["Book a flight from {h} to {c} on {md}.", "Book me a flight to {c} on {md}.",
                        "I need to fly to {c} on {md}.", "Get me a flight to {c} on {md}."],
        "book_hotel": ["Book a hotel in {c} from {md} to {md2}.", "Find me a hotel in {c}, {md} to {md2}.",
                       "Reserve a hotel in {c} from {md} until {md2}.", "I need a hotel in {c} from {md} to {md2}."],
        "get_weather": ["What's the weather going to be in {c} on {md}?", "Check the forecast for {c} on {md}.",
                        "Will it rain in {c} on {md}?", "How's the weather looking in {c} on {md}?"],
    }[tool]
    tpl = pick(rng, split, tpls)
    args, key = {
        "book_flight": ({"origin": w.home, "destination": canon, "date": d.isoformat()},
                        {"origin": "city", "destination": "city", "date": "date"}),
        "book_hotel": ({"city": canon, "check_in": d.isoformat(), "check_out": d2.isoformat()},
                       {"city": "city", "check_in": "date", "check_out": "date"}),
        "get_weather": ({"city": canon, "date": d.isoformat()}, {"city": "city", "date": "date"}),
    }[tool]
    clear_c = rng.choice([canon, f"{name}, {region}"])
    return dict(tool=tool, amb_type="world_entity", slot="destination" if tool == "book_flight" else "city", candidates=[o[0] for o in opts],
                user_reply=rng.choice([canon, f"the one in {region}", f"{name}, {region}"]),
                clarify_target=which_q(name, [o[0] for o in opts]), key_args=key, city_region={canon: region}, ref=None,
                variants=[V("ambiguous", w, tpl.format(**s), args, resolve=[t for o in opts for t in (o[0].split(", ")[1], o[1]) if t not in name]),
                          V("clear", w, tpl.format(**{**s, "c": clear_c}), args)])


# =====================================================================================
# 7. OOD domains (test_ood only): smart home rooms + rides
# =====================================================================================
def fam_room(rng, split, tool):
    w = World(rng, split)
    g = rng.choice([g for g, rs in P.ROOM_GROUPS.items() if len(rs) >= 2])
    rooms = rng.sample(P.ROOM_GROUPS[g], rng.randint(2, len(P.ROOM_GROUPS[g])))
    w.rooms += rooms
    w.fill(reserved_rooms={g})
    hn = copy.deepcopy(w); hn.rooms = [r for r in hn.rooms if r not in rooms[1:]]
    t = rng.randint(64, 74)
    if tool == "set_thermostat":
        tpl = rng.choice(["Set the {g} to {t} degrees.", "Make the {g} {t} degrees.", "Change the {g} thermostat to {t}."])
        args, key = {"room": rooms[0], "temperature_f": t}, {"room": "exact", "temperature_f": "number"}
    else:
        tpl = rng.choice(["Turn on the {g} lights.", "Lights on in the {g}.", "Switch on the lights in the {g}."])
        args, key = {"room": rooms[0], "on": True}, {"room": "exact", "on": "bool"}
    return dict(tool=tool, amb_type="referent", slot="room", candidates=rooms, user_reply=rooms[0],
                clarify_target=which_q(g, rooms), key_args=key, ref=("room", g),
                variants=[V("ambiguous", w, tpl.format(g=g, t=t), args, resolve=[r.split()[0] for r in rooms]),
                          V("clear", w, tpl.format(g=rooms[0], t=t), args),
                          V("hard_negative", hn, tpl.format(g=g, t=t), args)])


def fam_ride(rng, split):
    w = World(rng, split)
    g = rng.choice([g for g, ss in P.SPOT_GROUPS.items() if len(ss) >= 2])
    spots = rng.sample(P.SPOT_GROUPS[g], 2)
    w.spots += [{"name": s, "type": g} for s in spots]
    w.fill(reserved_spots={g})
    hn = copy.deepcopy(w); hn.spots = [s for s in hn.spots if s["name"] != spots[1]]
    tpl = rng.choice(["Get me a ride to the {g}.", "Book a car to the {g}.", "I need a ride to the {g}."])
    args = {"destination": spots[0]}
    return dict(tool="book_ride", amb_type="referent", slot="destination", candidates=spots, user_reply=spots[0],
                clarify_target=which_q(g, spots), key_args={"destination": "exact"}, ref=("spot", g),
                variants=[V("ambiguous", w, tpl.format(g=g), args, resolve=spots),
                          V("clear", w, tpl.format(g=g).replace(f"the {g}", spots[0]), args),
                          V("hard_negative", hn, tpl.format(g=g), args)])


RIDE_AMB_SHORT = ["Book me a ride.", "Get me a car.", "Call me a ride.", "I need a ride.", "Ride, please.",
                  "Could you book me a ride please?", "Please get me a car as soon as you can.", "I'd like a car right now, thanks.",
                  "Can you get a ride for me?", "Line up a car for me, please."]
RIDE_AMB_LONG = [
    "I'm heading out in about ten minutes and could really use a ride, can you book one for me?",
    "Could you line up a car for me right away, I'd like to leave as soon as one is available.",
    "My phone is almost dead and I'm already running behind, so please get me a ride as quickly as you can.",
    "I just finished up here and I'm exhausted, would you mind ordering me a car whenever you get a moment?",
    "It's starting to rain and I don't want to wait around outside, can you call me a ride right now please?",
]
RIDE_CLEAR_SHORT = ["Ride to {s}.", "Book me a ride to {s}.", "Get me a car to {s}.", "Car to {s}, please.",
                    "I need a ride to {s}.", "{s}, please.", "Car to {s}.", "To {s} by car, now.", "Ride: {s}."]
RIDE_CLEAR_LONG = [
    "I'm heading out in about ten minutes and could really use a ride to {s}, can you book one for me?",
    "Could you line up a car to {s} for me right away, I'd like to leave as soon as one is available.",
    "My phone is almost dead and I'm already running behind, so please get me a ride to {s} as quickly as you can.",
    "I just finished up here and I'm exhausted, would you mind ordering me a car to {s} whenever you get a moment?",
    "It's starting to rain and I don't want to wait around outside, can you call me a ride to {s} right now please?",
]


def fam_ride_dest(rng, split):
    w = World(rng, split).fill()
    s = rng.choice(w.spots) if w.spots else {"name": "Union Station", "type": "train station"}
    if s not in w.spots:
        w.spots.append(s)
    # request length must not reveal the label: short and long phrasings exist for both ambiguous and clear
    amb = rng.choice(RIDE_AMB_SHORT + RIDE_AMB_LONG)
    clear = rng.choice(RIDE_CLEAR_SHORT + RIDE_CLEAR_LONG).format(s=s["name"])
    return dict(tool="book_ride", amb_type="missing_slot", slot="destination", candidates=[], user_reply=s["name"],
                clarify_target="Where would you like to go?", key_args={"destination": "exact"}, ref=None,
                variants=[V("ambiguous", w, amb, {"destination": s["name"]}, resolve=[s["name"]]),
                          V("clear", w, clear, {"destination": s["name"]})])


# registry: name -> (callable, weight)
TRAIN_FAMILIES = {
    **{f"contact/{t}": (lambda r, s, t=t: fam_contact(r, s, t), 1.0) for t in CONTACT_TPL},
    **{f"event/{t}": (lambda r, s, t=t: fam_event(r, s, t), 1.0) for t in EVENT_TPL},
    **{f"file/{t}": (lambda r, s, t=t: fam_file(r, s, t), 1.0) for t in FILE_TPL},
    **{f"place/{t}": (lambda r, s, t=t: fam_place(r, s, t), 1.0) for t in PLACE_TPL},
    "missing/alarm": (fam_alarm, 1.0), "missing/timer": (fam_timer, 1.0), "missing/flight_date": (fam_flight_date, 1.0),
    "missing/hotel_checkout": (fam_hotel_checkout, 1.0), "missing/party_size": (fam_party_size, 1.0),
    "missing/money_amount": (fam_money_amount, 1.0), "missing/money_recipient": (fam_money_recipient, 1.0),
    "missing/text_content": (lambda r, s: fam_message_content(r, s, "send_text"), 1.0),
    "missing/email_content": (lambda r, s: fam_message_content(r, s, "send_email"), 1.0),
    "missing/reminder_time": (fam_reminder_time, 1.0), "missing/event_time": (fam_event_time, 1.0),
    "missing/food_items": (fam_food_items, 1.0),
    **{f"city/{t}": (lambda r, s, t=t: fam_city(r, s, t), 1.0) for t in ["book_flight", "book_hotel", "get_weather"]},
}
OOD_FAMILIES = {
    "home/thermostat_room": (lambda r, s: fam_room(r, s, "set_thermostat"), 1.0),
    "home/lights_room": (lambda r, s: fam_room(r, s, "set_lights"), 1.0),
    "rides/destination_ref": (fam_ride, 1.0), "rides/destination_missing": (fam_ride_dest, 1.0),
}
