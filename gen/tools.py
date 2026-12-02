"""Tool schemas (OpenAI-style function specs) grouped by domain. 'home' and 'rides' are OOD-only."""


def _fn(name, desc, props, required=None):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object",
                       "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
                       "required": required if required is not None else list(props)}}}


TOOLS = {
    # communication
    "send_text": ("comms", _fn("send_text", "Send a text message to a contact", {
        "to": ("string", "full contact name"), "text": ("string", "message text")})),
    "send_email": ("comms", _fn("send_email", "Send an email to a contact", {
        "to": ("string", "full contact name"), "subject": ("string", ""), "body": ("string", ""),
        "attachment": ("string", "optional file path")}, ["to", "subject", "body"])),
    "call": ("comms", _fn("call", "Place a phone call", {"contact": ("string", "full contact name")})),
    # calendar & time
    "create_event": ("calendar", _fn("create_event", "Create a calendar event", {
        "title": ("string", ""), "start": ("string", "ISO datetime YYYY-MM-DDTHH:MM"),
        "duration_minutes": ("number", ""), "attendees": ("string", "comma-separated full contact names")})),
    "move_event": ("calendar", _fn("move_event", "Reschedule an existing calendar event", {
        "event_title": ("string", "exact title of the existing event"), "new_start": ("string", "ISO datetime")})),
    "cancel_event": ("calendar", _fn("cancel_event", "Cancel an existing calendar event", {
        "event_title": ("string", "exact title of the existing event")})),
    "create_reminder": ("calendar", _fn("create_reminder", "Create a reminder", {
        "text": ("string", ""), "datetime": ("string", "ISO datetime")})),
    "set_alarm": ("calendar", _fn("set_alarm", "Set an alarm", {"datetime": ("string", "ISO datetime")})),
    "set_timer": ("calendar", _fn("set_timer", "Start a countdown timer", {"minutes": ("number", "")})),
    # travel
    "book_flight": ("travel", _fn("book_flight", "Book a one-way flight", {
        "origin": ("string", "City, State/Country"), "destination": ("string", "City, State/Country"),
        "date": ("string", "YYYY-MM-DD")})),
    "book_hotel": ("travel", _fn("book_hotel", "Book a hotel", {
        "city": ("string", "City, State/Country"), "check_in": ("string", "YYYY-MM-DD"), "check_out": ("string", "YYYY-MM-DD")})),
    "get_weather": ("travel", _fn("get_weather", "Get the weather forecast", {
        "city": ("string", "City, State/Country"), "date": ("string", "YYYY-MM-DD")})),
    # money
    "transfer_money": ("money", _fn("transfer_money", "Send money to a contact", {
        "to": ("string", "full contact name"), "amount_usd": ("number", "")})),
    # files
    "delete_file": ("files", _fn("delete_file", "Permanently delete a file", {"path": ("string", "file path")})),
    "open_file": ("files", _fn("open_file", "Open a file", {"path": ("string", "file path")})),
    # food
    "book_restaurant": ("food", _fn("book_restaurant", "Reserve a table", {
        "restaurant": ("string", "restaurant name"), "datetime": ("string", "ISO datetime"), "party_size": ("number", "")})),
    "order_food": ("food", _fn("order_food", "Place a delivery order", {
        "restaurant": ("string", "restaurant name"), "items": ("string", "comma-separated items")})),
    # ---- OOD domains
    "set_thermostat": ("home", _fn("set_thermostat", "Set a room's thermostat", {
        "room": ("string", "room name"), "temperature_f": ("number", "degrees Fahrenheit")})),
    "set_lights": ("home", _fn("set_lights", "Turn a room's lights on or off", {
        "room": ("string", "room name"), "on": ("boolean", "")})),
    "book_ride": ("rides", _fn("book_ride", "Book a car ride from the user's current location", {
        "destination": ("string", "saved place name or address")})),
}
OOD_DOMAINS = {"home", "rides"}
IRREVERSIBLE = {"transfer_money", "delete_file", "cancel_event", "send_email", "send_text", "book_flight", "book_hotel"}


def tool_list(target, rng, split, k=7):
    """Target tool plus k random distractors from the allowed domains, shuffled."""
    allowed = [n for n, (d, _) in TOOLS.items() if n != target and (split == "test_ood" or d not in OOD_DOMAINS)]
    names = [target] + rng.sample(allowed, k)
    rng.shuffle(names)
    return [TOOLS[n][1] for n in names]
