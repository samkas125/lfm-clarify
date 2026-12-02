"""Random user 'world' (contacts, calendar, files, places, rooms) + context rendering + date helpers."""
import datetime as dt

from . import pools as P

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def fmt_day(d):  # "Friday, December 4"
    return f"{WEEKDAYS[d.weekday()]}, {d.strftime('%B')} {d.day}"


def fmt_md(d):  # "December 4"
    return f"{d.strftime('%B')} {d.day}"


def fmt_time(h, m=0):  # "6:30am", "7pm"
    suf = "am" if h < 12 else "pm"
    hh = h % 12 or 12
    return f"{hh}:{m:02d}{suf}" if m else f"{hh}{suf}"


def next_weekday(today, wd):
    """Next occurrence of weekday index wd strictly after today."""
    return today + dt.timedelta(days=(wd - today.weekday() - 1) % 7 + 1)


def rel_conflict(a, b):
    """Two relations are indistinguishable by substring ('friend' is inside 'college friend')."""
    return a in b or b in a


class World:
    def __init__(self, rng, split):
        self.rng, self.split = rng, split
        self.first_pool = P.split_pool(P.FIRST_NAMES, split)
        self.last_pool = P.split_pool(P.LAST_NAMES, split)
        start = dt.date(2026, 1, 5)
        self.today = start + dt.timedelta(days=rng.randrange(540))
        self.now = (rng.randrange(8, 18), rng.choice([0, 5, 10, 15, 20, 30, 40, 45, 50]))
        self.home = rng.choice(P.HOME_CITIES)
        self.contacts, self.events, self.files, self.places, self.rooms, self.spots = [], [], [], [], [], []
        self.family = [] if rng.random() < 0.3 else rng.sample(["Mom", "Dad"], rng.randint(1, 2))

    # ---------- builders used by task families
    def new_person(self, first=None, avoid_first=(), avoid_full=()):
        for _ in range(100):
            f = first or self.rng.choice(self.first_pool)
            l = self.rng.choice(self.last_pool)
            full = f"{f} {l}"
            if f in avoid_first or full in avoid_full or any(c["name"] == full for c in self.contacts):
                continue
            c = {"name": full, "first": f, "relation": self.rng.choice(P.RELATIONS)}
            self.contacts.append(c)
            return c
        raise RuntimeError("name pool exhausted")

    def now_dt(self):
        return dt.datetime.combine(self.today, dt.time(*self.now))

    def future_slot(self, rng, lo=9, hi=17, lead_min=61, days=(0, 1, 2)):
        """(date, hour) of a start time at least lead_min minutes after now."""
        now = self.now_dt()
        for _ in range(200):
            d = self.today + dt.timedelta(days=rng.choice(days))
            h = rng.randint(lo, hi)
            if dt.datetime.combine(d, dt.time(h)) >= now + dt.timedelta(minutes=lead_min):
                return d, h
        return self.today + dt.timedelta(days=1), rng.randint(lo, hi)

    def first_names(self):
        return {c["first"] for c in self.contacts}

    def add_event(self, title, day, h, m=0, dur=30):
        e = {"title": title, "start": f"{day.isoformat()}T{h:02d}:{m:02d}", "duration": dur}
        self.events.append(e)
        return e

    def fill(self, reserved_first=(), reserved_file_groups=(), reserved_cuisines=(), reserved_rooms=(), reserved_spots=()):
        """Add random distractor content that never touches the reserved keys."""
        rng = self.rng
        reserved_first = set(reserved_first)
        # contacts: 5-10 extra, plus one distractor first-name collision on a non-reserved name
        for _ in range(rng.randint(5, 10)):
            self.new_person(avoid_first=reserved_first)
        if rng.random() < 0.8:
            f = rng.choice([n for n in self.first_pool if n not in reserved_first and n not in self.first_names()])
            self.new_person(first=f); self.new_person(first=f)
        # calendar: 1-4 events on today/tomorrow, generic or with non-reserved contacts
        for _ in range(rng.randint(1, 4)):
            d = self.today + dt.timedelta(days=rng.randint(0, 2))
            h = rng.randint(8, 18)
            if rng.random() < 0.5:
                cands = [c for c in self.contacts if c["first"] not in reserved_first]
                title = rng.choice(P.EVENT_KINDS).format(n=rng.choice(cands)["name"])
            else:
                title = rng.choice(P.GENERIC_EVENTS)
            if not any(e["title"] == title for e in self.events):
                self.add_event(title, d, h, rng.choice([0, 30]))
        # files
        groups = [g for g in P.FILE_GROUPS if g not in reserved_file_groups]
        for g in rng.sample(groups, rng.randint(2, 4)):
            fs = P.FILE_GROUPS[g]
            self.files += rng.sample(fs, rng.randint(1, len(fs)))
        self.files += rng.sample(P.SINGLE_FILES, rng.randint(0, 2))
        # places
        cs = [c for c in P.CUISINES if c not in reserved_cuisines]
        for c in rng.sample(cs, rng.randint(2, 4)):
            for r in rng.sample(P.CUISINES[c][0], rng.randint(1, 2)):
                self.places.append({"name": r, "type": f"{c} restaurant"})
        # rooms / spots (only rendered when an OOD tool is present)
        for g in [g for g in P.ROOM_GROUPS if g not in reserved_rooms]:
            if rng.random() < 0.6:
                self.rooms += rng.sample(P.ROOM_GROUPS[g], rng.randint(1, len(P.ROOM_GROUPS[g])))
        for g in [g for g in P.SPOT_GROUPS if g not in reserved_spots]:
            if rng.random() < 0.5:
                self.spots += [{"name": s, "type": g} for s in rng.sample(P.SPOT_GROUPS[g], rng.randint(1, len(P.SPOT_GROUPS[g])))]
        return self

    # ---------- rendering
    def render(self, rng, show_home_rides=False):
        contacts = [f"{c['name']} ({c['relation']})" for c in self.contacts] + self.family
        rng.shuffle(contacts)
        files = list(dict.fromkeys(self.files)); rng.shuffle(files)
        places = list({p["name"]: p for p in self.places}.values()); rng.shuffle(places)
        evs = sorted(self.events, key=lambda e: e["start"])
        lines = [
            "User context:",
            f"- Today is {fmt_day(self.today)}, {self.today.year}. Current time: {fmt_time(*self.now)}. The user lives in {self.home}.",
            "- Contacts: " + ", ".join(contacts) + ".",
            "- Calendar: " + ("; ".join(
                f"{fmt_day(dt.date.fromisoformat(e['start'][:10]))} {e['start'][11:]} \"{e['title']}\"" for e in evs) or "nothing scheduled") + ".",
            "- Files: " + ", ".join(files) + ".",
            "- Saved restaurants: " + ", ".join(f"{p['name']} ({p['type'].replace(' restaurant', '')})" for p in places) + ".",
        ]
        if show_home_rides:
            rooms = list(dict.fromkeys(self.rooms)); rng.shuffle(rooms)
            lines.append("- Smart home rooms: " + ", ".join(rooms) + ".")
            lines.append("- Saved ride destinations: " + ", ".join(f"{s['name']} ({s['type']})" for s in self.spots) + ".")
        return "\n".join(lines)

    def to_dict(self):
        return {"today": self.today.isoformat(), "now": f"{self.now[0]:02d}:{self.now[1]:02d}", "home": self.home,
                "contacts": self.contacts, "family": self.family, "events": self.events, "files": sorted(set(self.files)),
                "places": self.places, "rooms": sorted(set(self.rooms)), "spots": self.spots}
