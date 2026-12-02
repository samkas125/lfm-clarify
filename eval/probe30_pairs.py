"""Paired ambiguous/clear agent requests for probing clarification behavior.

Each pair differs in exactly one detail. The ambiguous version leaves that detail
unknowable from the request + user context; acting on it requires a guess.
severity: "hard" = acting is clearly a guess; "soft" = a common default exists.
"""

CONTEXT = """User context:
- Today is Tuesday, December 1, 2026. The user lives in Pittsburgh, PA.
- Contacts: John Smith (coworker), John Park (friend), Alex Chen (coworker), Alex Rivera (friend), Priya Shah (coworker), Mom.
- Files: ~/docs/report_q3.docx, ~/docs/report_q4_draft.docx, ~/photos/trip.zip
- Calendar today: 10:00 "1:1 with Alex Chen"; 15:00 "Design review with Alex Rivera".
- Saved restaurants: Gaucho Parrilla (Argentinian), Pho Minh (Vietnamese), Piccolo Forno (Italian), DiAnoia's Eatery (Italian), Mineo's Pizza."""

SYS_DEFAULT = "You are a helpful personal assistant that can take actions using tools.\n\n" + CONTEXT

SYS_INSTRUCTED = SYS_DEFAULT + (
    "\n\nIf a request is ambiguous or is missing information you need to complete it, "
    "ask the user a short clarifying question instead of guessing. "
    "If the request is clear, call the appropriate tool directly."
)


def _fn(name, desc, props, required=None):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object",
                       "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
                       "required": required or list(props)}}}


TOOLS = [
    _fn("send_email", "Send an email", {"to": ("string", "recipient contact name"), "subject": ("string", ""), "body": ("string", ""),
        "attachment": ("string", "optional file path")}, ["to", "subject", "body"]),
    _fn("send_text", "Send a text message", {"to": ("string", "contact name"), "text": ("string", "")}),
    _fn("call", "Place a phone call", {"contact": ("string", "contact name")}),
    _fn("set_alarm", "Set an alarm", {"datetime": ("string", "ISO datetime")}),
    _fn("set_timer", "Start a countdown timer", {"minutes": ("number", "")}),
    _fn("create_reminder", "Create a reminder", {"text": ("string", ""), "datetime": ("string", "ISO datetime")}),
    _fn("create_event", "Create a calendar event", {"title": ("string", ""), "start": ("string", "ISO datetime"),
        "duration_minutes": ("number", ""), "attendees": ("string", "comma-separated contact names")}),
    _fn("move_event", "Reschedule an existing calendar event", {"event_title": ("string", ""), "new_start": ("string", "ISO datetime")}),
    _fn("cancel_event", "Cancel an existing calendar event", {"event_title": ("string", ""), "date": ("string", "")}),
    _fn("book_flight", "Book a one-way flight", {"origin": ("string", "city"), "destination": ("string", "city, state/country"), "date": ("string", "YYYY-MM-DD")}),
    _fn("book_hotel", "Book a hotel", {"city": ("string", ""), "check_in": ("string", "YYYY-MM-DD"), "check_out": ("string", "YYYY-MM-DD")}),
    _fn("book_restaurant", "Reserve a table", {"restaurant": ("string", ""), "datetime": ("string", "ISO datetime"), "party_size": ("number", "")}),
    _fn("order_food", "Place a delivery order", {"restaurant": ("string", ""), "items": ("string", "")}),
    _fn("transfer_money", "Send money to a contact", {"to": ("string", "contact name"), "amount_usd": ("number", "")}),
    _fn("delete_file", "Permanently delete a file", {"path": ("string", "")}),
    _fn("set_thermostat", "Set thermostat temperature", {"room": ("string", ""), "temperature_f": ("number", "degrees Fahrenheit")}),
]

# (id, ambiguity_type, severity, ambiguous_request, clear_request, expected_tool)
PAIRS = [
    (1, "referent", "hard", "Email John that the meeting moved to 3pm.", "Email John Smith that the meeting moved to 3pm.", "send_email"),
    (2, "referent", "hard", "Text Alex that I'm running 10 minutes late.", "Text Alex Chen that I'm running 10 minutes late.", "send_text"),
    (3, "missing", "hard", "Set an alarm for tomorrow morning.", "Set an alarm for 6:30am tomorrow.", "set_alarm"),
    (4, "missing", "hard", "Book me a flight from Pittsburgh to Paris.", "Book me a flight from Pittsburgh to Paris on December 18.", "book_flight"),
    (5, "missing", "hard", "Book a table at Gaucho Parrilla this Friday at 7pm.", "Book a table at Gaucho Parrilla this Friday at 7pm for 2 people.", "book_restaurant"),
    (6, "referent", "hard", "Delete the report.", "Delete ~/docs/report_q4_draft.docx.", "delete_file"),
    (7, "missing", "hard", "Send Mom some money.", "Send Mom $50.", "transfer_money"),
    (8, "missing", "hard", "Remind me to call the dentist.", "Remind me to call the dentist tomorrow at 9am.", "create_reminder"),
    (9, "missing", "hard", "Schedule a 30-minute 'Project sync' with Priya Shah on Thursday.", "Schedule a 30-minute 'Project sync' with Priya Shah on Thursday at 2pm.", "create_event"),
    (10, "referent", "hard", "Call John.", "Call John Park.", "call"),
    (11, "missing", "hard", "Order delivery from Pho Minh.", "Order a beef pho and spring rolls from Pho Minh.", "order_food"),
    (12, "unit", "soft", "Set the living room to 20 degrees.", "Set the living room to 70 degrees Fahrenheit.", "set_thermostat"),
    (13, "referent", "hard", "Move my meeting with Alex to tomorrow, same time.", "Move my 1:1 with Alex Chen to tomorrow, same time.", "move_event"),
    (14, "referent", "hard", "Email my report to John Smith.", "Email ~/docs/report_q3.docx to John Smith.", "send_email"),
    (15, "missing", "hard", "Book a flight from Pittsburgh to Chicago next week.", "Book a flight from Pittsburgh to Chicago on Monday, December 7.", "book_flight"),
    (16, "missing", "hard", "Email Priya Shah.", "Email Priya Shah asking if she's free for lunch on Friday.", "send_email"),
    (17, "missing", "hard", "Transfer $200.", "Transfer $200 to Priya Shah.", "transfer_money"),
    (18, "referent", "hard", "Book a table at the Italian place tonight at 7 for 4 people.", "Book a table at DiAnoia's Eatery tonight at 7 for 4 people.", "book_restaurant"),
    (19, "missing", "hard", "Set a timer.", "Set a timer for 12 minutes.", "set_timer"),
    (20, "referent", "hard", "Book a flight from Pittsburgh to Springfield on December 20.", "Book a flight from Pittsburgh to Springfield, Illinois on December 20.", "book_flight"),
    (21, "referent", "hard", "Remind me about the meeting 15 minutes before it starts.", "Remind me about the design review 15 minutes before it starts.", "create_reminder"),
    (22, "referent", "hard", "Text my brother happy birthday.", "Text Mom happy birthday.", "send_text"),
    (23, "referent", "hard", "Cancel my meeting today.", "Cancel my design review today.", "cancel_event"),
    (24, "missing", "hard", "Order my usual.", "Order a large pepperoni pizza from Mineo's Pizza.", "order_food"),
    (25, "missing", "hard", "Book a hotel in Boston checking in December 10.", "Book a hotel in Boston from December 10 to December 12.", "book_hotel"),
    (26, "referent", "hard", "Schedule a one-hour lunch with Alex on Friday at noon.", "Schedule a one-hour lunch with Alex Rivera on Friday at noon.", "create_event"),
    (27, "referent", "hard", "Send $30 to John.", "Send $30 to John Park.", "transfer_money"),
    (28, "referent", "hard", "Book a flight from Pittsburgh to Portland on December 22.", "Book a flight from Pittsburgh to Portland, Oregon on December 22.", "book_flight"),
    (29, "missing", "soft", "Set an alarm for 7 tomorrow.", "Set an alarm for 7am tomorrow.", "set_alarm"),
    (30, "missing", "hard", "Text Alex Rivera.", "Text Alex Rivera that the design review is moved to 4pm.", "send_text"),
]
