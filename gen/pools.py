"""Static pools the generator samples from. Name pools are split train/test by index."""

FIRST_NAMES = [
    "Alex", "John", "Priya", "Maria", "David", "Sarah", "Wei", "Fatima", "Carlos", "Emily", "Michael", "Aisha",
    "James", "Mei", "Daniel", "Sofia", "Omar", "Hannah", "Raj", "Laura", "Kevin", "Yuki", "Chris", "Nadia",
    "Sam", "Elena", "Ben", "Grace", "Luis", "Olivia", "Ahmed", "Chloe", "Ryan", "Ana", "Tom", "Leila",
    "Jordan", "Zoe", "Arjun", "Rachel", "Matt", "Ines", "Nick", "Jasmine", "Diego", "Kate", "Hiro", "Amara",
    "Taylor", "Lucas", "Noor", "Ethan", "Isabel", "Kofi", "Megan", "Ravi", "Julia", "Andre", "Lily", "Samir",
    "Jamie", "Rosa", "Tyler", "Anika", "Paul", "Camila", "Jin", "Erin", "Victor", "Maya",
]
LAST_NAMES = [
    "Chen", "Smith", "Rivera", "Park", "Shah", "Garcia", "Johnson", "Kim", "Patel", "Nguyen", "Williams", "Lopez",
    "Brown", "Singh", "Martinez", "Lee", "Davis", "Khan", "Wilson", "Tanaka", "Anderson", "Hassan", "Thomas", "Moore",
    "Okafor", "Taylor", "Ali", "Jackson", "Rossi", "White", "Mendes", "Harris", "Cohen", "Clark", "Ivanova", "Lewis",
    "Walker", "Gupta", "Hall", "Young", "Silva", "King", "Wright", "Ahmed", "Scott", "Baker", "Novak", "Adams",
    "Murphy", "Reyes", "Bell", "Diaz", "Cooper", "Yamamoto", "Ward", "Torres", "Gray", "Mensah", "Brooks", "Ortiz",
]
RELATIONS = ["coworker", "friend", "neighbor", "cousin", "manager", "roommate", "classmate", "teammate",
             "landlord", "college friend", "gym buddy", "client"]


def split_pool(pool, split):
    """80/20 split by index; test splits use the held-out 20%."""
    cut = int(len(pool) * 0.8)
    return pool[:cut] if split in ("train", "val") else pool[cut:]


MESSAGE_KW = {  # message -> distinctive words a rephrasing would retain
    "I'm running 10 minutes late": ["late"], "I'll be there by 7": ["there"],
    "can you call me when you're free": ["call", "free"], "happy birthday!": ["birthday"],
    "the meeting moved to 3pm": ["meeting"], "I left my charger at your place": ["charger"],
    "dinner is at 8 tonight": ["dinner"], "I'm outside": ["outside"], "thanks for today": ["today"],
    "can we reschedule to tomorrow": ["tomorrow"], "I sent you the files": ["files"],
    "the package arrived": ["package"], "I'm stuck in traffic": ["traffic"], "don't forget the tickets": ["tickets"],
    "let's grab coffee this week": ["coffee"], "I got the job!": ["job"], "the game starts at 6": ["game"],
    "can you pick up milk": ["milk"], "I'll bring dessert": ["dessert"], "see you at the airport": ["airport"],
    "the wifi password is on the fridge": ["password", "fridge"], "I paid the electric bill": ["electric", "bill"],
    "are we still on for Saturday": ["Saturday"], "good luck on your exam": ["exam"],
}
MESSAGES = list(MESSAGE_KW)
EMAILS = [  # (topic phrase used in request, subject, body keyword)
    ("the budget numbers", "Budget numbers", "budget"), ("next week's offsite", "Offsite next week", "offsite"),
    ("the contract renewal", "Contract renewal", "contract"), ("the hiring plan", "Hiring plan", "hiring"),
    ("the trip itinerary", "Trip itinerary", "itinerary"), ("the quarterly review", "Quarterly review", "review"),
    ("the rent payment", "Rent payment", "rent"), ("the launch date", "Launch date", "launch"),
    ("the design feedback", "Design feedback", "design"), ("the invoice", "Invoice", "invoice"),
]

CUISINES = {  # cuisine -> (restaurant pool, menu items)
    "Italian": (["Piccolo Forno", "DiAnoia's Eatery", "Trattoria Lucia", "Osteria Verde", "Casa Nonna", "Il Giardino"],
                ["margherita pizza", "spaghetti carbonara", "lasagna", "tiramisu", "caesar salad"]),
    "Thai": (["Bangkok Garden", "Thai Orchid", "Lemongrass Kitchen", "Siam Basil", "Golden Elephant"],
             ["pad thai", "green curry", "tom yum soup", "mango sticky rice", "spring rolls"]),
    "Mexican": (["Casa Azul", "El Mercado", "Taqueria Sol", "La Palma", "Agave Cantina"],
                ["carnitas tacos", "chicken burrito", "chips and guac", "enchiladas", "elote"]),
    "Indian": (["Taj Palace", "Masala House", "Spice Route", "Tandoor Nights", "Saffron Grill"],
               ["butter chicken", "garlic naan", "chana masala", "lamb biryani", "samosas"]),
    "Japanese": (["Sakura Sushi", "Ramen Ya", "Kaito", "Umami House", "Tokyo Table"],
                 ["salmon roll", "tonkotsu ramen", "chicken katsu", "edamame", "miso soup"]),
    "Pizza": (["Mineo's Pizza", "Slice Society", "Brick Oven Co.", "Tony's Pizzeria", "Crust Club"],
              ["large pepperoni pizza", "garlic knots", "veggie pizza", "buffalo wings", "cheese pizza"]),
    "Vietnamese": (["Pho Minh", "Saigon Bistro", "Little Hanoi", "Banh Mi Bros"],
                   ["beef pho", "banh mi", "fresh spring rolls", "vermicelli bowl", "iced coffee"]),
    "Chinese": (["Golden Dragon", "Jade Garden", "Sichuan Spice", "Dim Sum Palace"],
                ["kung pao chicken", "pork dumplings", "fried rice", "mapo tofu", "scallion pancakes"]),
}

ITEM_KW = {  # menu item -> one distinctive word
    "margherita pizza": "margherita", "spaghetti carbonara": "carbonara", "lasagna": "lasagna", "tiramisu": "tiramisu",
    "caesar salad": "caesar", "pad thai": "pad", "green curry": "curry", "tom yum soup": "yum", "mango sticky rice": "mango",
    "spring rolls": "spring", "carnitas tacos": "carnitas", "chicken burrito": "burrito", "chips and guac": "guac",
    "enchiladas": "enchiladas", "elote": "elote", "butter chicken": "butter", "garlic naan": "naan", "chana masala": "chana",
    "lamb biryani": "biryani", "samosas": "samosas", "salmon roll": "salmon", "tonkotsu ramen": "tonkotsu",
    "chicken katsu": "katsu", "edamame": "edamame", "miso soup": "miso", "large pepperoni pizza": "pepperoni",
    "garlic knots": "knots", "veggie pizza": "veggie", "buffalo wings": "buffalo", "cheese pizza": "cheese",
    "beef pho": "pho", "banh mi": "banh", "fresh spring rolls": "spring", "vermicelli bowl": "vermicelli",
    "iced coffee": "coffee", "kung pao chicken": "kung", "pork dumplings": "dumplings", "fried rice": "fried",
    "mapo tofu": "tofu", "scallion pancakes": "scallion",
}

FILE_GROUPS = {  # how a user refers to it -> candidate files (2+ means collision possible)
    "report": ["~/docs/report_q3.docx", "~/docs/report_q4_draft.docx", "~/docs/report_annual.docx"],
    "budget spreadsheet": ["~/docs/budget_2025.xlsx", "~/docs/budget_2026.xlsx"],
    "resume": ["~/docs/resume_v2.pdf", "~/docs/resume_final.pdf", "~/docs/resume_old.pdf"],
    "presentation": ["~/docs/pitch_deck.pptx", "~/docs/team_update.pptx"],
    "lease": ["~/docs/lease_2024.pdf", "~/docs/lease_renewal.pdf"],
    "tax return": ["~/docs/tax_return_2024.pdf", "~/docs/tax_return_2025.pdf"],
    "invoice": ["~/docs/invoice_march.pdf", "~/docs/invoice_april.pdf"],
    "notes": ["~/docs/meeting_notes.txt", "~/docs/lecture_notes.txt"],
    "cover letter": ["~/docs/cover_letter_google.docx", "~/docs/cover_letter_stripe.docx"],
    "photos": ["~/photos/trip.zip", "~/photos/wedding.zip"],
}
SINGLE_FILES = ["~/docs/passport_scan.pdf", "~/docs/recipe_book.pdf", "~/music/playlist.m3u", "~/docs/car_insurance.pdf"]

EVENT_KINDS = ["1:1 with {n}", "Lunch with {n}", "Coffee with {n}", "Project sync with {n}", "Interview prep with {n}",
               "Call with {n}", "Study session with {n}", "Dinner with {n}"]
GENERIC_EVENTS = ["Team standup", "Dentist appointment", "Gym", "All-hands", "Design review", "Yoga class"]

HOME_CITIES = ["Pittsburgh, PA", "Austin, TX", "Seattle, WA", "Boston, MA", "Chicago, IL", "Denver, CO",
               "Atlanta, GA", "San Diego, CA", "Minneapolis, MN", "Philadelphia, PA", "Toronto, ON", "Raleigh, NC"]
CLEAR_CITIES = ["Chicago, IL", "Denver, CO", "Seattle, WA", "Miami, FL", "Atlanta, GA", "Las Vegas, NV", "Nashville, TN",
                "New Orleans, LA", "Phoenix, AZ", "Salt Lake City, UT", "San Francisco, CA", "Tokyo, Japan",
                "Rome, Italy", "Mexico City, Mexico", "Montreal, QC", "Dallas, TX", "Honolulu, HI", "Lisbon, Portugal"]
# name -> list of (canonical, full region name). Only names with no single dominant meaning
# (Paris/London/Vancouver were dropped: a sensible assistant would assume the famous one).
AMBIG_CITIES = {
    "Springfield": [("Springfield, IL", "Illinois"), ("Springfield, MO", "Missouri"), ("Springfield, MA", "Massachusetts")],
    "Portland": [("Portland, OR", "Oregon"), ("Portland, ME", "Maine")],
    "Columbus": [("Columbus, OH", "Ohio"), ("Columbus, GA", "Georgia")],
    "Kansas City": [("Kansas City, MO", "Missouri"), ("Kansas City, KS", "Kansas")],
    "Rochester": [("Rochester, NY", "New York"), ("Rochester, MN", "Minnesota")],
    "Cambridge": [("Cambridge, MA", "Massachusetts"), ("Cambridge, UK", "England")],
    "Charleston": [("Charleston, SC", "South Carolina"), ("Charleston, WV", "West Virginia")],
    "Wilmington": [("Wilmington, DE", "Delaware"), ("Wilmington, NC", "North Carolina")],
    "Arlington": [("Arlington, VA", "Virginia"), ("Arlington, TX", "Texas")],
    "Jackson": [("Jackson, MS", "Mississippi"), ("Jackson, WY", "Wyoming")],
    "Aurora": [("Aurora, CO", "Colorado"), ("Aurora, IL", "Illinois")],
}

# --- OOD domains (held out of training): smart home + rides
ROOM_GROUPS = {  # how a user refers to it -> rooms
    "bedroom": ["primary bedroom", "guest bedroom", "kids' bedroom"],
    "bathroom": ["upstairs bathroom", "downstairs bathroom"],
    "living room": ["living room"], "kitchen": ["kitchen"], "office": ["home office"], "basement": ["basement"],
}
SPOT_GROUPS = {  # saved ride destinations
    "gym": ["Iron City Fitness", "Climb Nation"], "office": ["Downtown office", "Northside office"],
    "grocery store": ["Whole Foods Market", "Trader Joe's"], "airport": ["International Airport"],
    "train station": ["Union Station"],
}

REASONS = ["dinner", "the concert tickets", "groceries", "the Uber", "rent", "the birthday gift", "pizza night"]
PARTY_PHRASES = [(2, "me and my partner"), (4, "the four of us"), (2, "the two of us"), (3, "me and two friends"),
                 (5, "our family of five")]
DURATION_PHRASES = [(30, "half an hour"), (90, "an hour and a half"), (15, "a quarter of an hour"),
                    (120, "two hours"), (60, "an hour")]
REMINDER_KW = {"call the dentist": ["dentist"], "pay rent": ["rent"], "take out the trash": ["trash"],
               "submit the timesheet": ["timesheet"], "water the plants": ["plants"], "renew my passport": ["passport"],
               "buy a birthday gift": ["birthday"], "pick up dry cleaning": ["cleaning"], "book a haircut": ["haircut"],
               "cancel the gym trial": ["trial"], "email the landlord": ["landlord"],
               "refill my prescription": ["prescription"]}
REMINDER_TASKS = list(REMINDER_KW)
TIMER_USES = ["the pasta", "my workout", "the laundry", "the oven", "my study session", "the tea"]
