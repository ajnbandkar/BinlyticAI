"""Run Binlytic's vision classifier, confidence gates, and sorting workflow.

Module documentation reviewed 2026-08-30.
"""

import asyncio
import base64
import difflib
import io
import json
import os
import queue
import tempfile
import threading
import time
import wave
from collections import Counter, deque
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
import cv2
import serial
try:
    from pygrabber.dshow_graph import FilterGraph
except ImportError:
    FilterGraph = None
try:
    import speech_recognition as sr
except ImportError:
    sr = None
try:
    import edge_tts
except ImportError:
    edge_tts = None
try:
    from playsound import playsound
except ImportError:
    playsound = None
try:
    import winsound
except ImportError:
    winsound = None
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from urllib.parse import quote, urlencode

# OpenCV and PyTorch each spin up their own all-cores thread pool by default;
# running them together makes them fight over the same CPU cores. Our OpenCV
# calls here are trivial (crop slicing, one color convert), so they don't
# need multithreading — freeing every core for CLIP inference instead. This
# only changes scheduling, not any computed value or classification result.
cv2.setNumThreads(1)
torch.set_num_threads(os.cpu_count() or 4)


MODEL_NAME = "openai/clip-vit-base-patch32"
LEARNING_FILE_CHECK_INTERVAL_SECONDS = 5.0
RULE_PROFILE = "Toronto 2026 public/commercial profile"
RULE_SOURCE = (
    "https://www.toronto.ca/services-payments/recycling-organics-garbage/"
    "houses/changes-to-recycling-program/"
)

CAMERA_INDEX = int(os.getenv("WASTEVISION_CAMERA_INDEX", "3"))
# Names that identify a virtual/software camera (phone-as-webcam apps,
# streaming software) rather than the laptop's real built-in camera.
VIRTUAL_CAMERA_NAME_MARKERS = ("iriun", "obs", "virtual", "droidcam", "epoccam", "snap camera")
BUILTIN_CAMERA_NAME_MARKERS = ("integrated", "internal", "built-in", "laptop", "front camera", "face time", "facetime")
SERIAL_PORT = os.getenv("WASTEVISION_SERIAL_PORT", "COM5")
VOICE_ENABLED = False
DASHBOARD_API = os.getenv(
    "WASTEVISION_DASHBOARD_API",
    "http://127.0.0.1:8000",
).rstrip("/")
TRASHCAN_ID = os.getenv("WASTEVISION_BIN_ID", "WV-001")
LEARNING_FILE = (
    Path(__file__).resolve().parent
    / "dashboard"
    / "data"
    / "learning.json"
)
TEXT_SCORE_WEIGHT = 0.45
LEARNED_IMAGE_WEIGHT = 0.55
LEARNED_MATCH_MIN_SIMILARITY = 0.88
UNKNOWN_CAPTURE_COOLDOWN_SECONDS = 10
UNKNOWN_CAPTURE_EXCLUSIONS = {
    "empty background",
    "human hand or person",
    "human face or person",
}
MIN_OBJECT_DISTANCE_CM = float(os.getenv("WASTEVISION_MIN_OBJECT_DISTANCE_CM", "10"))
MAX_OBJECT_DISTANCE_CM = float(os.getenv("WASTEVISION_MAX_OBJECT_DISTANCE_CM", "20"))
# We cannot measure true centimeters from a normal webcam without calibration,
# so this acts as an approximate size gate for the requested 10-20 cm working
# range. Lowering the min makes small items easier to detect; lowering the max
# lets closer/larger items through.
MIN_OBJECT_AREA_RATIO = float(os.getenv("WASTEVISION_MIN_OBJECT_AREA_RATIO", "0.006"))
MAX_OBJECT_AREA_RATIO = float(os.getenv("WASTEVISION_MAX_OBJECT_AREA_RATIO", "0.55"))
MIN_COSINE_SIMILARITY = float(
    os.getenv("WASTEVISION_MIN_SIMILARITY", "0.20")
)
MIN_WINNING_MARGIN = float(
    os.getenv("WASTEVISION_MIN_MARGIN", "0.008")
)
CONFLICT_MARGIN = float(
    os.getenv("WASTEVISION_CONFLICT_MARGIN", "0.015")
)

#works perfect by karthik and binlytic.com
BIN_FRIENDLY_NAMES = {
    "RECYCLING": "recycling",
    "COMPOST": "compost",
    "GARBAGE": "garbage",
    "E-WASTE": "electronics",
}

# Warm, natural-sounding Microsoft Edge neural voice (free, no API key) —
# used instead of the robotic default Windows SAPI voice.
EDGE_TTS_VOICES = {
    "en": "en-US-AriaNeural",
}

# Voice answers are matched against short label/alias phrases (see
# WasteItem.aliases), which run "closer" together in CLIP's text space than
# a phrase does against the long visual-description prompts used for the
# camera, so this can stay looser than MIN_COSINE_SIMILARITY.
VOICE_MATCH_MIN_SIMILARITY = float(
    os.getenv("WASTEVISION_VOICE_MATCH_MIN_SIMILARITY", "0.30")
)

# The bin never lets a shopper pick a bin directly by voice — that defeats
# sorting. Instead, when the camera can't identify an item, the assistant
# asks what it is and matches the answer against the same item database the
# camera uses, then sorts to whichever bin that match actually calls for.
VOICE_QUERY_COOLDOWN_SECONDS = 20
VOICE_LISTEN_TIMEOUT_SECONDS = 10
VOICE_PHRASE_TIME_LIMIT_SECONDS = 10
SUPPORTED_LANGUAGES = [
    {
        "code": "en",
        "speech": "en-US",
        "voice_hint": "english",
        "prompt": "What do you have?",
        "fallback": "Sorry, I still couldn't tell what that is. Please put it in the unknown box.",
    },
]


# Recognition and sorting rules are intentionally separate. Edit this table
# after confirming the mall's contract; do not rewrite visual prompts.
LOCAL_BIN_RULES = {
    "plastic beverage bottle": "RECYCLING",
    "metal food or drink can": "RECYCLING",
    "glass bottle or jar": "RECYCLING",
    "clean paper or cardboard package": "RECYCLING",
    "clean paper bag sheet or booklet": "RECYCLING",
    "paper drink cup or carton": "GARBAGE",
    "rigid plastic cup container or lid": "RECYCLING",
    "clean foam food package": "RECYCLING",
    "fruit peel or core": "COMPOST",
    "loose meal leftovers": "COMPOST",
    "bread sandwich pizza or pastry": "COMPOST",
    "coffee grounds or tea bag": "COMPOST",
    "flexible snack wrapper or plastic film": "GARBAGE",
    "used tissue napkin or paper towel": "GARBAGE",
    "plastic straw or disposable cutlery": "GARBAGE",
    "thermal cash register receipt": "GARBAGE",
    "greasy or wet paper package": "GARBAGE",
    "black plastic takeout container": "GARBAGE",
    "disposable mask or glove": "GARBAGE",
    "empty background": "UNKNOWN",
    "human hand or person": "UNKNOWN",
    "phone electronic device or cable": "E-WASTE",
    "battery or hazardous small item": "UNKNOWN",
    "reusable plastic toy or case": "GARBAGE",
    "clothing wallet keys or glasses": "GARBAGE",
    "pen pencil or small tool": "GARBAGE",
    "broken glass ceramic or sharp object": "UNKNOWN",
    "medicine blister pack or medical item": "UNKNOWN",
    "wood rubber or mixed material object": "GARBAGE",
    "food still inside packaging": "GARBAGE",
}

# If a visually "clean" class barely beats its contaminated version, do not
# open a bin. CLIP cannot reliably measure grease or food residue.
CONFLICT_LABELS = {
    "clean paper or cardboard package": {
        "greasy or wet paper package",
        "food still inside packaging",
    },
    "clean paper bag sheet or booklet": {
        "used tissue napkin or paper towel",
        "greasy or wet paper package",
    },
    "rigid plastic cup container or lid": {
        "black plastic takeout container",
        "food still inside packaging",
    },
    "clean foam food package": {
        "food still inside packaging",
    },
}

# Independent wet/dry signal, separate from the bin-category prompts above.
# Wetness is intentionally object-aware: the same visual cue means different
# things for a bottle, a tissue, cardboard, or a wrapper.
GENERIC_WET_DRY_PROMPTS = [
    ("a wet or soaked item with visible liquid or sheen", True),
    ("a damp or dripping piece of waste", True),
    ("a dry item with no visible moisture or liquid", False),
    ("a clean dry piece of packaging or waste", False),
]

# Backward-compatible alias for older parts of the file that still reference
# the original wet/dry prompt bank name.
WET_DRY_PROMPTS = GENERIC_WET_DRY_PROMPTS

WET_PROMPT_BANKS = [
    (
        ("bottle", "jar", "can", "cup", "carton"),
        [
            "a drink container with visible liquid inside",
            "a bottle or cup with condensation or water droplets",
            "a damp beverage container with a wet surface",
        ],
        [
            "a dry empty drink container",
            "a clean empty bottle or cup with no visible moisture",
            "a dry beverage container with a matte clean surface",
        ],
    ),
    (
        ("tissue", "napkin", "paper towel", "receipt", "paper", "cardboard", "box", "package"),
        [
            "a soaked tissue or paper towel with dark damp patches",
            "a soggy paper item that looks softened by liquid",
            "wet cardboard or paper with visible moisture stains",
        ],
        [
            "a dry tissue, napkin, or paper towel",
            "a crisp dry paper item with no moisture stains",
            "a dry cardboard or paper package that still looks stiff",
        ],
    ),
    (
        ("wrapper", "film", "bag", "packet", "takeout", "container", "lid", "cutlery", "straw", "glove", "mask"),
        [
            "a wet plastic wrapper with liquid shine or droplets",
            "a damp food wrapper or takeout container with moisture on the surface",
            "a greasy or wet disposable item with visible sheen",
        ],
        [
            "a dry plastic wrapper or dry takeout container",
            "a clean dry disposable item with no visible moisture",
            "a dry wrapper, lid, or container with a matte surface",
        ],
    ),
    (
        ("glass",),
        [
            "a glass container with condensation or water droplets",
            "a wet glass bottle or jar with a shiny damp surface",
            "a glass item with visible moisture on the outside",
        ],
        [
            "a dry glass bottle or jar",
            "a clean dry glass container with no visible moisture",
            "a dry glass item with a clear hard surface",
        ],
    ),
]

WET_CONFIDENCE_THRESHOLD = 0.56

# Fast second-pass check for containers that may still hold liquid inside.
# Only bottle/cup/carton-style items run through this extra step.
LIQUID_CONFIDENCE_THRESHOLD = 0.52
LIQUID_PROMPT_BANKS = [
    (
        ("bottle", "jar", "cup", "carton"),
        [
            "a clear plastic water bottle with a visible water line",
            "a partially full bottle with liquid pooled at the bottom",
            "a cup or bottle holding liquid inside",
            "a carton that still contains drink",
        ],
        [
            "an empty drink container with no visible liquid",
            "a dry bottle or cup with no liquid level",
            "an empty carton with no drink remaining",
            "a drained bottle or cup with only air inside",
        ],
    ),
]

# Per-destination wet-item count that triggers a wet-contamination warning.
WET_WARNING_THRESHOLD = 5


class WasteItem:
    def __init__(self, label, prompts, aliases=None):
        self.label = label
        self.bin_type = LOCAL_BIN_RULES[label]
        self.prompts = prompts
        # Plain everyday nouns a shopper might actually say out loud, used
        # only for matching spoken answers — kept separate from the visual
        # prompts above, which describe how the item looks to the camera.
        self.aliases = aliases or []


class StablePrediction:
    """Keep a short history and accept the current label almost immediately."""

    def __init__(self, window_size=3, required_votes=2):
        self.history = deque(maxlen=window_size)
        self.required_votes = required_votes

    def clear(self):
        self.history.clear()

    def add(self, item, score):
        if item.label == "empty background":
            self.clear()
            return item, score, True

        self.history.append((item, score))
        counts = Counter(item.label for item, _ in self.history)
        winning_label, votes = counts.most_common(1)[0]
        matches = [
            (item, score)
            for item, score in self.history
            if item.label == winning_label
        ]
        average_score = sum(score for _, score in matches) / len(matches)
        return matches[-1][0], average_score, votes >= self.required_votes


def build_items():
    """Broad visual classes that CLIP can reasonably separate."""

    return [
        # RECYCLING -------------------------------------------------------
        WasteItem("plastic beverage bottle", [
            "a plastic drink bottle with a narrow neck screw cap and rounded shoulders",
            "a clear or colored water bottle with thin hollow sides and label",
            "a crushed beverage bottle still showing its small opening and cap ring",
            "a sideways plastic soda bottle with bottle neck and curved base",
        ], aliases=["water bottle", "soda bottle", "pop bottle", "plastic bottle", "juice bottle", "sports drink bottle", "gatorade bottle"]),
        WasteItem("metal food or drink can", [
            "a metal beverage can with round ends straight sides and pull tab",
            "a steel food can with rolled rim paper label and hollow center",
            "a crushed aluminum can showing thin shiny metal and printed graphics",
            "a sideways metal can with circular end and cylinder-shaped body",
        ], aliases=["soda can", "pop can", "soup can", "tin can", "aluminum can", "energy drink can", "beer can"]),
        WasteItem("glass bottle or jar", [
            "a heavy glass bottle with thick clear walls narrow neck and hard base",
            "a wide glass food jar with screw ridges around its open mouth",
            "a green brown or clear glass container with sharp light reflections",
            "an intact glass package lying sideways with a thick solid bottom",
        ], aliases=["glass jar", "jam jar", "pickle jar", "wine bottle", "beer bottle", "glass bottle"]),
        WasteItem("clean paper or cardboard package", [
            "a dry cardboard shipping box with broad flaps and thick layered edges",
            "a thin cereal or retail box with printed panels and small folding tabs",
            "a clean flattened paper package with straight folds and no food marks",
            "a partly crushed cardboard box that remains dry clean and stiff",
        ], aliases=["cardboard box", "shipping box", "cereal box", "amazon box", "package", "shoe box", "gift box"]),
        WasteItem("clean paper bag sheet or booklet", [
            "a clean paper shopping bag with folded sides and paper handles",
            "a dry flyer newspaper or office sheet covered with printed text",
            "a magazine or booklet made from several flat joined paper pages",
            "clean folded paper with sharp edges and no food or liquid stains",
        ], aliases=["paper bag", "newspaper", "flyer", "magazine", "office paper", "envelope", "gift bag", "shopping bag", "brochure", "pamphlet"]),
        WasteItem("paper drink cup or carton", [
            "a paper coffee cup with sloped sides rolled top edge and printed wall",
            "a milk or juice carton with sealed folds and plastic pour cap",
            "a crushed paper drink cup still showing its round rim and coated wall",
            "a small drink carton with square sides and a sealed straw opening",
        ], aliases=["coffee cup", "milk carton", "juice box", "juice carton", "paper cup", "bubble tea cup", "boba cup", "smoothie cup", "iced coffee cup"]),
        WasteItem("rigid plastic cup container or lid", [
            "a clear plastic drink cup with wide open rim and sloped hollow sides",
            "a rigid plastic food tub or tray with raised edges and hollow center",
            "a clear food box with a joined lid locking rim and corner lines",
            "a round plastic cup lid with snap edge and straw opening",
        ], aliases=["plastic cup", "plastic container", "tupperware", "plastic lid", "yogurt cup", "salad container", "deli container"]),
        WasteItem("clean foam food package", [
            "a white foam takeout box with thick light walls and joined lid",
            "a foam plate cup or tray showing tiny pressed white beads",
            "a clean foam food container with rounded corners and no food residue",
            "a partly crushed white foam package that keeps its thick soft shape",
        ], aliases=["styrofoam container", "foam cup", "foam tray", "styrofoam plate"]),

        # COMPOST ---------------------------------------------------------
        WasteItem("fruit peel or core", [
            "a banana peel with long yellow strips pale inside and dark stem",
            "an apple core with seeds stem wet flesh and bitten peel ends",
            "orange or lemon peel with bright bumpy skin and thick white inside",
            "irregular moist fruit skin or core with no wrapper or container",
        ], aliases=["banana peel", "apple core", "orange peel", "fruit peel", "vegetable scraps"]),
        WasteItem("loose meal leftovers", [
            "a loose pile of cooked rice noodles vegetables meat or beans",
            "mixed wet meal scraps with sauce and several soft food pieces",
            "partly eaten food removed from every wrapper plate and container",
            "irregular cooked leftovers spread as loose pieces in the sorting area",
        ], aliases=["leftover food", "food scraps", "rice", "noodles", "leftovers", "fries", "salad"]),
        WasteItem("bread sandwich pizza or pastry", [
            "a bitten sandwich or burger with bread around visible layered filling",
            "a triangle pizza slice with crust sauce melted cheese and toppings",
            "a donut muffin or pastry showing baked crumb glaze or flaky layers",
            "partly eaten bread-based food with bite marks and no packaging",
        ], aliases=["sandwich", "pizza slice", "bread", "donut", "muffin", "pastry", "cookie", "bagel", "croissant"]),
        WasteItem("coffee grounds or tea bag", [
            "a damp pile of tiny dark brown used coffee grounds",
            "a wet tea bag with paper cover string and small tag",
            "a brown-stained paper coffee filter holding used coffee pieces",
            "soft wet drink-making waste removed from cups pods and wrappers",
        ], aliases=["coffee grounds", "tea bag", "coffee filter", "coffee pod"]),

        # GARBAGE ---------------------------------------------------------
        WasteItem("flexible snack wrapper or plastic film", [
            "a crinkled chip candy or granola wrapper with shiny printed layers",
            "a thin plastic shopping bag with handles wrinkles and soft folds",
            "clear product wrap that bends stretches and collapses completely flat",
            "a crushed flexible food packet with sealed edges and no rigid shape",
        ], aliases=["chip bag", "candy wrapper", "plastic wrap", "plastic bag", "granola bar wrapper", "gum wrapper", "popcorn bag", "candy bar wrapper"]),
        WasteItem("used tissue napkin or paper towel", [
            "a white facial tissue crushed into a soft wrinkled wad",
            "a food napkin with printed pattern grease sauce or drink stains",
            "a torn paper towel showing soft soaking fibers and uneven edges",
            "used thin absorbent paper that looks softer than office paper",
        ], aliases=["tissue", "napkin", "paper towel", "kleenex", "wet wipe", "baby wipe", "disinfectant wipe", "makeup wipe"]),
        WasteItem("plastic straw or disposable cutlery", [
            "a long narrow plastic drinking straw with a small hollow opening",
            "a plastic fork with handle and several short pointed teeth",
            "a plastic spoon with long handle and oval eating bowl",
            "a thin plastic knife with handle and rough cutting edge",
        ], aliases=["straw", "plastic fork", "plastic spoon", "plastic knife", "cutlery", "boba straw", "bubble tea straw"]),
        WasteItem("thermal cash register receipt", [
            "a long narrow white receipt printed with rows of tiny prices",
            "a cash register slip showing store name date subtotal tax and total",
            "a curled thermal paper strip with barcode numbers and straight cut edges",
            "a crumpled receipt still showing dense black text in narrow columns",
        ], aliases=["receipt", "cash register receipt", "parking ticket", "movie ticket stub", "coupon", "boarding pass"]),
        WasteItem("greasy or wet paper package", [
            "a pizza box with dark see-through grease stains and stuck food crumbs",
            "a cardboard food box with sauce marks wet spots and softened paper",
            "an oily paper plate or carton with visible food residue",
            "dirty crushed cardboard that looks stained damp or no longer stiff",
        ], aliases=["greasy pizza box", "oily box", "wet cardboard", "dirty box"]),
        WasteItem("black plastic takeout container", [
            "a black plastic food tray with wide open top and raised edge",
            "a dark takeout box with hard smooth walls and flat bottom",
            "a black plastic meal container with separate food sections",
            "a crushed dark plastic food package that blocks light through its walls",
        ], aliases=["takeout container", "to go box", "black plastic tray", "sushi container", "salad bowl"]),
        WasteItem("disposable mask or glove", [
            "a folded surgical face mask with pleats and thin ear loops",
            "a disposable latex or nitrile glove lying flat with finger shapes",
            "a used blue or white face mask with a metal nose strip",
            "a single-use protective mask or glove with no other packaging",
        ], aliases=["mask", "face mask", "surgical mask", "n95", "glove", "disposable glove", "latex glove"]),

        # UNKNOWN / NO SERVO ---------------------------------------------
        WasteItem("empty background", [
            "an empty sorting area showing only the flat fixed table surface",
            "a clear inspection box containing no object hand or waste",
            "a plain background with no item near the center",
            "an unused waste scanner showing only its normal background",
        ]),
        WasteItem("human hand or person", [
            "a close-up human fingertip showing skin ridges and a rounded fingernail",
            "one large human finger close to the camera filling most of the image",
            "a human hand showing palm knuckles fingers skin and fingernails",
            "a human face showing eyes nose mouth hair and skin",
            "a person showing head shoulders arms or upper body",
            "human fingers or a thumb holding an object near the camera lens",
        ]),
        WasteItem("phone electronic device or cable", [
            "a smartphone with flat glass screen side buttons and camera lenses",
            "a charger cable with wire and metal USB connector",
            "earbuds power bank remote or electronic device with ports and buttons",
            "a small powered object containing a screen wire plug or circuit parts",
        ], aliases=["phone", "smartphone", "charger", "charging cable", "earbuds", "headphones", "electronics", "earbuds case", "smartwatch", "power bank", "usb drive"]),
        WasteItem("battery or hazardous small item", [
            "a small cylinder battery with metal ends and plus minus markings",
            "a flat round coin battery made from shiny metal",
            "a rectangular nine volt battery with two top connectors",
            "a small hazardous power cell that must not enter an automatic bin",
        ], aliases=["battery", "batteries", "lighter", "aerosol can"]),
        WasteItem("reusable plastic toy or case", [
            "a puzzle cube with colored square tiles on several sides",
            "a reusable toy made from thick solid plastic pieces",
            "a hard plastic case with latch handle or moving hinge",
            "a solid plastic product without a bottle neck cup rim or food space",
        ], aliases=["toy", "rubber duck", "action figure", "plastic case", "lego"]),
        WasteItem("clothing wallet keys or glasses", [
            "a fabric shirt sock glove or hat with cloth folds and sewn seams",
            "a wallet with card slots stitched edges and center fold",
            "metal keys with cut teeth attached to a round key ring",
            "a pair of glasses with two lenses folding arms and nose bridge",
        ], aliases=["shirt", "sock", "wallet", "keys", "glasses", "umbrella", "hairbrush", "hat", "belt", "id card", "gift card", "lanyard", "sunglasses"]),
        WasteItem("pen pencil or small tool", [
            "a pen with narrow barrel pocket clip and pointed writing tip",
            "a wooden pencil with sharpened graphite point and painted sides",
            "a small screwdriver tool with handle metal shaft and shaped tip",
            "a reusable writing or hand tool with a long solid body",
        ], aliases=["pen", "pencil", "screwdriver", "scissors", "marker"]),
        WasteItem("broken glass ceramic or sharp object", [
            "jagged transparent broken glass pieces with sharp irregular edges",
            "a broken ceramic cup or plate showing thick white cracked pieces",
            "a loose blade needle or sharp metal object with pointed end",
            "a dangerous broken item that could cut a person or collection bag",
        ], aliases=["broken glass", "broken plate", "broken mug", "knife", "blade", "needle"]),
        WasteItem("medicine blister pack or medical item", [
            "a medicine blister pack with pills under clear plastic bubbles",
            "a flat foil-backed tablet package with several round empty pockets",
            "a syringe bandage medicine tube or small healthcare item",
            "medical packaging with printed dose text foil plastic or pill shapes",
        ], aliases=["medicine", "pills", "bandage", "syringe", "medical waste", "band aid", "hand sanitizer bottle", "cough drop wrapper"]),
        WasteItem("wood rubber or mixed material object", [
            "a wooden chopstick stick or small wood piece with visible grain",
            "a rubber band rubber toy or flexible dark rubber item",
            "an object made from several joined materials that cannot be separated",
            "a reusable solid object that is not food or disposable packaging",
        ], aliases=["chopstick", "rubber band", "wood piece", "wooden item"]),
        WasteItem("food still inside packaging", [
            "a takeout container still holding visible food sauce or liquid",
            "a wrapped sandwich pastry or meal with food and packaging together",
            "a cup bottle tray or box that is still partly full",
            "mixed food and wrapper material that must be separated before sorting",
        ], aliases=["unfinished food", "food in a container", "leftover takeout"]),
    ]


class WasteVisionAI:
    def __init__(self, camera_index=CAMERA_INDEX):
        print("Loading CLIP model...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(MODEL_NAME).to(
            self.device
        ).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        self.items = build_items()

        print("Precomputing balanced text features...")
        self.text_features = self.build_text_features()
        if VOICE_ENABLED:
            self.voice_features = self.build_voice_features()
        self.item_index_by_label = {
            item.label: index for index, item in enumerate(self.items)
        }
        self.wet_dry_is_wet = [is_wet for _, is_wet in WET_DRY_PROMPTS]
        self.wet_dry_text_features = self.encode_text(
            [prompt for prompt, _ in WET_DRY_PROMPTS]
        )
        self.learned_prototypes = {}
        self.learning_file_mtime = 0
        self.learning_file_last_checked_at = 0.0
        self.load_learned_references(force=True)
        print(f"Text features ready for {len(self.items)} broad classes.")
        print(f"Rule profile: {RULE_PROFILE}")
        print(f"Rule source: {RULE_SOURCE}")

        # Faster but still stable: confirm after two matching reads.
        # Two-frame confirmation keeps it fast, but avoids one-off flicker.
        self.stable_prediction = StablePrediction(window_size=2, required_votes=2)
        self.current_label = "none"
        self.current_bin = "UNKNOWN"
        self.current_similarity = 0.0
        self.current_margin = 0.0
        self.current_command = "U"
        self.current_state = "READY"
        self.current_top = []
        self.current_wet = False
        self.current_wet_confidence = 0.0
        self.current_liquid = False
        self.current_liquid_confidence = 0.0
        self.current_perception_verb = "looks"
        self.current_gate_hint = ""
        self.timer_started_at = None
        self.timer_frozen_elapsed = None
        self.timer_candidate_key = None
        self.last_sent_command = None
        self.hardware_cycle_active = False
        self.last_unknown_capture_at = 0.0
        self.last_unknown_capture_label = None
        self.arduino = None
        self.dashboard_queue = queue.Queue(maxsize=50)
        self.latest_frame_lock = threading.Lock()
        self.latest_frame = None

        if SERIAL_PORT:
            self.connect_arduino(SERIAL_PORT)

        self.frame_count = 0
        self.classify_every_n_frames = 1
        self.classify_interval_seconds = float(
            os.getenv("WASTEVISION_CLASSIFY_INTERVAL_SECONDS", "0.0222")
        )
        self.last_classify_at = 0.0
        self.classify_busy = False
        self.cap, resolved_index, resolved_backend = self.open_camera_stream(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 680)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 420)
        self.cap.set(cv2.CAP_PROP_FPS, 45)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"Using camera index {resolved_index} via {resolved_backend}.")
        haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(str(haar_path)) if haar_path.exists() else None
        if self.face_cascade is None or self.face_cascade.empty():
            print("Face detection guard unavailable; continuing without it.")

        if VOICE_ENABLED:
            self.voice_queue = queue.Queue()
            self.start_speech_output()

            self.voice_recognizer = None
            self.microphone = None
            self.last_voice_query_at = 0.0
            self.last_voice_query_label = None
            self.setup_voice_assistant()

            self.speak(
                "Hi there! Show me your item and I'll sort it for you.",
                lang="en",
            )
        threading.Thread(target=self._dashboard_worker, daemon=True).start()
        threading.Thread(target=self._classifier_worker, daemon=True).start()
        print(f"Ready. Running on {self.device}.")

    @staticmethod
    def resolve_real_camera_index(preferred_index):
        """Prefer a real external webcam over virtual or built-in cameras."""
        if FilterGraph is None:
            return preferred_index
        try:
            device_names = FilterGraph().get_input_devices()
        except Exception:
            return preferred_index

        def is_virtual(name):
            lowered = name.lower()
            return any(marker in lowered for marker in VIRTUAL_CAMERA_NAME_MARKERS)

        def is_builtin(name):
            lowered = name.lower()
            return any(marker in lowered for marker in BUILTIN_CAMERA_NAME_MARKERS)

        if 0 <= preferred_index < len(device_names):
            name = device_names[preferred_index]
            if not is_virtual(name) and not is_builtin(name):
                return preferred_index

        for index, name in enumerate(device_names):
            if not is_virtual(name) and not is_builtin(name):
                print(f"Using external webcam index {index} ({name}).")
                return index

        if 0 <= preferred_index < len(device_names) and not is_virtual(device_names[preferred_index]):
            return preferred_index

        for index, name in enumerate(device_names):
            if not is_virtual(name):
                print(f"Camera index {preferred_index} looked virtual/unavailable; using index {index} ({name}) instead.")
                return index

        return preferred_index

    @staticmethod
    def open_camera_stream(preferred_index):
        """Open the first real webcam we can find.

        We try the requested index first, then fall back across common camera
        indices and both Windows backends. This avoids getting stuck on a bad
        index when the USB webcam is actually on a different slot.
        """

        selected_index = WasteVisionAI.resolve_real_camera_index(preferred_index)
        candidate_indices = []
        for index in (selected_index, preferred_index):
            if index not in candidate_indices:
                candidate_indices.append(index)
        for index in range(0, 10):
            if index not in candidate_indices:
                candidate_indices.append(index)

        backend_candidates = []
        if hasattr(cv2, "CAP_DSHOW"):
            backend_candidates.append(("DSHOW", cv2.CAP_DSHOW))
        if hasattr(cv2, "CAP_MSMF"):
            backend_candidates.append(("MSMF", cv2.CAP_MSMF))
        backend_candidates.append(("DEFAULT", 0))

        for index in candidate_indices:
            for backend_name, backend in backend_candidates:
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap, index, backend_name
                cap.release()

        return cv2.VideoCapture(preferred_index, cv2.CAP_DSHOW), preferred_index, "DSHOW"

    def extract_features(self, output, modality):
        """Support old and new Transformers CLIP return types."""

        if isinstance(output, torch.Tensor):
            return output

        attribute = "text_embeds" if modality == "text" else "image_embeds"
        projected = getattr(output, attribute, None)
        if isinstance(projected, torch.Tensor):
            return projected

        pooled = getattr(output, "pooler_output", None)
        from_hidden_state = False
        if not isinstance(pooled, torch.Tensor):
            hidden = getattr(output, "last_hidden_state", None)
            if isinstance(hidden, torch.Tensor):
                pooled = hidden[:, 0, :]
                from_hidden_state = True

        if not isinstance(pooled, torch.Tensor):
            raise TypeError(
                f"Could not extract CLIP {modality} features from "
                f"{type(output).__name__}."
            )

        projection = (
            self.model.text_projection
            if modality == "text"
            else self.model.visual_projection
        )
        if not from_hidden_state and pooled.shape[-1] == projection.out_features:
            return pooled
        if pooled.shape[-1] != projection.in_features:
            raise ValueError(
                f"Unexpected CLIP {modality} width {pooled.shape[-1]}."
            )
        return projection(pooled)

    def encode_text(self, prompts):
        inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model.get_text_features(**inputs)
            features = self.extract_features(output, "text")
            return F.normalize(features, dim=-1)

    def build_text_features(self):
        prototypes = []
        for item in self.items:
            prompts = [
                f"{item.label}: {prompt}"
                for prompt in item.prompts
            ]
            features = self.encode_text(prompts)
            prototypes.append(F.normalize(features.mean(dim=0), dim=0))
        return torch.stack(prototypes)

    def build_voice_features(self):
        """Short label/alias phrases for matching spoken answers — these sit
        much closer to a shopper's own words than the long visual prompts
        above, which are written to describe how an item looks on camera."""

        prototypes = []
        for item in self.items:
            phrases = [item.label] + item.aliases
            features = self.encode_text(phrases)
            prototypes.append(F.normalize(features.mean(dim=0), dim=0))
        return torch.stack(prototypes)

    def get_image_features(self, images):
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model.get_image_features(**inputs)
            features = self.extract_features(output, "image")
            return F.normalize(features, dim=-1)

    def load_learned_references(self, force=False):
        # Checking the file's mtime on every classification (every ~1s) adds
        # a needless syscall per cycle; a new learned reference becoming
        # visible a few seconds later than instantly doesn't matter.
        now = time.monotonic()
        if not force and now - self.learning_file_last_checked_at < LEARNING_FILE_CHECK_INTERVAL_SECONDS:
            return
        self.learning_file_last_checked_at = now

        if not LEARNING_FILE.exists():
            self.learned_prototypes = {}
            return

        modified_at = LEARNING_FILE.stat().st_mtime
        if not force and modified_at == self.learning_file_mtime:
            return

        try:
            data = json.loads(LEARNING_FILE.read_text(encoding="utf-8"))
            expected_width = self.text_features.shape[-1]
            loaded = {}
            for label, reference in data.get("references", {}).items():
                if label not in self.item_index_by_label:
                    continue
                prototype_values = reference["prototype"]
                if len(prototype_values) != expected_width:
                    print(
                        f"Skipping learned reference '{label}': prototype has "
                        f"{len(prototype_values)} dims, expected {expected_width} "
                        "(likely saved by a different CLIP model or an older bug). "
                        "Delete it from dashboard/data/learning.json to clear this."
                    )
                    continue
                prototype = torch.tensor(
                    prototype_values,
                    dtype=torch.float32,
                    device=self.device,
                )
                loaded[label] = F.normalize(prototype, dim=0)
            self.learned_prototypes = loaded
            self.learning_file_mtime = modified_at
            print(f"Loaded {len(loaded)} learned visual classes.")
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Could not load learned references: {error}")

    def crop_regions(self, frame):
        # A second "wide" crop used to be averaged in alongside this one for
        # a small accuracy gain, but it doubled CLIP inference cost per
        # classification on CPU-only hardware — not worth it without a GPU.
        height, width = frame.shape[:2]
        tight = frame[
            int(height * 0.16):int(height * 0.72),
            int(width * 0.22):int(width * 0.78),
        ]
        return (tight,)

    def object_within_distance_gate(self, frame):
        """Best-effort proximity gate for a normal webcam.

        We cannot measure true centimeters from an uncalibrated camera.
        Instead, we approximate the requested 10-20 cm zone by checking
        whether the most salient object in the crop is neither tiny/far away
        nor so large that it is likely too close or covering the camera.
        """

        crop = self.crop_regions(frame)[0]
        if crop.size == 0:
            return False, "hold item 10-20 cm from camera"

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        edges = cv2.Canny(gray, 40, 120)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            if laplacian_var < 45.0:
                return False, "bring item into the yellow box"
            return True, ""

        crop_area = float(crop.shape[0] * crop.shape[1])
        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / crop_area if crop_area else 0.0
        x, y, w, h = cv2.boundingRect(largest)
        cx = x + (w / 2.0)
        cy = y + (h / 2.0)
        center_x = crop.shape[1] / 2.0
        center_y = crop.shape[0] / 2.0

        if area_ratio < MIN_OBJECT_AREA_RATIO and laplacian_var < 60.0:
            return False, "move item closer"
        if area_ratio > MAX_OBJECT_AREA_RATIO:
            return False, "move item a little farther"
        if abs(cx - center_x) > crop.shape[1] * 0.38 or abs(cy - center_y) > crop.shape[0] * 0.40:
            return False, "center the item in the box"
        return True, ""

    def human_face_present(self, frame):
        """Keep the camera focused on waste items, not shoppers' faces."""

        if self.face_cascade is None or self.face_cascade.empty():
            return False

        crop = self.crop_regions(frame)[0]
        if crop.size == 0:
            return False

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(48, 48),
        )
        return len(faces) > 0

    def rank_frame(self, frame):
        self.load_learned_references()
        images = [
            Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            for crop in self.crop_regions(frame)
        ]
        image_features = self.get_image_features(images)
        image_feature = F.normalize(image_features.mean(dim=0), dim=0)
        similarities = image_feature @ self.text_features.T

        for label, prototype in self.learned_prototypes.items():
            index = self.item_index_by_label[label]
            learned_score = image_feature @ prototype
            if learned_score >= LEARNED_MATCH_MIN_SIMILARITY:
                similarities[index] = (
                    TEXT_SCORE_WEIGHT * similarities[index]
                    + LEARNED_IMAGE_WEIGHT * learned_score
                )

        scores, indices = torch.topk(similarities, min(5, len(self.items)))
        ranked = [
            (self.items[index], float(score))
            for score, index in zip(scores.tolist(), indices.tolist())
        ]
        return ranked, image_feature

    def classify_wetness(self, image_feature, label=""):
        """Object-aware wet/dry read on the same crop.

        We use a narrower prompt bank for the detected object so a wet bottle,
        a soaked tissue, and a damp cardboard box do not all get judged the
        same way.
        """

        label_text = str(label or "").lower()
        wet_prompts, dry_prompts = self.select_wet_dry_prompts(label_text)
        prompts = wet_prompts + dry_prompts

        prompt_features = self.encode_text(prompts)
        scores = image_feature @ prompt_features.T
        probabilities = scores.softmax(dim=0)
        best_index = int(probabilities.argmax())
        is_wet = best_index < len(wet_prompts)
        confidence = float(probabilities[best_index])

        if is_wet and confidence < WET_CONFIDENCE_THRESHOLD:
            return False, confidence
        return is_wet, confidence

    def select_wet_dry_prompts(self, label_text):
        for keywords, wet_prompts, dry_prompts in WET_PROMPT_BANKS:
            if any(keyword in label_text for keyword in keywords):
                return wet_prompts, dry_prompts
        return GENERIC_WET_DRY_PROMPTS[:2], GENERIC_WET_DRY_PROMPTS[2:]

    def should_treat_as_liquid_contamination(self, label_text):
        label_text = str(label_text or "").lower()
        return any(keyword in label_text for keyword in ("bottle", "jar", "cup", "carton"))

    def select_liquid_prompts(self, label_text):
        for keywords, liquid_prompts, dry_prompts in LIQUID_PROMPT_BANKS:
            if any(keyword in label_text for keyword in keywords):
                return liquid_prompts, dry_prompts
        return [], []

    def classify_liquid_content(self, image_feature, label=""):
        """Fast object-aware liquid-inside check for containers only."""

        label_text = str(label or "").lower()
        liquid_prompts, dry_prompts = self.select_liquid_prompts(label_text)
        if not liquid_prompts:
            return False, 0.0

        prompts = liquid_prompts + dry_prompts
        prompt_features = self.encode_text(prompts)
        scores = image_feature @ prompt_features.T
        probabilities = scores.softmax(dim=0)
        best_index = int(probabilities.argmax())
        has_liquid = best_index < len(liquid_prompts)
        confidence = float(probabilities[best_index])

        if has_liquid and confidence < LIQUID_CONFIDENCE_THRESHOLD:
            return False, confidence
        return has_liquid, confidence

    def contamination_conflict(self, ranked):
        best_item, best_score = ranked[0]
        conflicts = CONFLICT_LABELS.get(best_item.label, set())
        for item, score in ranked[1:]:
            if item.label in conflicts and best_score - score < CONFLICT_MARGIN:
                return item
        return None

    def start_speech_output(self):
        if not VOICE_ENABLED:
            return
        if edge_tts is None or playsound is None:
            print(
                "Voice feedback unavailable: pip install edge-tts "
                "playsound==1.2.2 to enable spoken responses."
            )
            return
        threading.Thread(target=self._speech_worker, daemon=True).start()

    def _speech_worker(self):
        while True:
            text, lang = self.voice_queue.get()
            voice = EDGE_TTS_VOICES.get(lang, EDGE_TTS_VOICES["en"])
            path = None
            try:
                path = self._synthesize_speech(text, voice)
                playsound(path)
            except Exception as error:
                print(f"Speech playback failed: {error}")
            finally:
                if path:
                    try:
                        os.remove(path)
                    except OSError:
                        pass

    @staticmethod
    def _synthesize_speech(text, voice):
        fd, path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)

        async def run():
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(path)

        asyncio.run(run())
        return path

    def speak(self, text, lang="en"):
        if not VOICE_ENABLED:
            return
        print(f"SPEAKING [{lang}]: {text}")
        if edge_tts is not None and playsound is not None:
            self.voice_queue.put((text, lang))

    def speak_blocking(self, text, lang="en"):
        """Speak one line synchronously so the next step can wait for it."""

        print(f"SPEAKING [{lang}]: {text}")
        if edge_tts is None or playsound is None:
            return
        voice = EDGE_TTS_VOICES.get(lang, EDGE_TTS_VOICES["en"])
        path = None
        try:
            path = self._synthesize_speech(text, voice)
            playsound(path)
        except Exception as error:
            print(f"Speech playback failed: {error}")
        finally:
            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass

    @staticmethod
    def play_detection_chime():
        """A short two-tone 'buu-bum' acknowledgment chime — plays once
        whenever an object first shows up in frame, before we know yet
        whether it'll be confidently sorted or need to ask about it.
        winsound.Beep can't fade, so this synthesizes two faded tones into
        an in-memory WAV (~0.4s total) instead of using hard on/off beeps."""

        if winsound is None:
            return
        try:
            sample_rate = 44100
            tone_specs = [(392, 0.18), (523, 0.18)]
            gap_seconds = 0.04
            chunks = []
            for frequency, duration in tone_specs:
                sample_count = int(sample_rate * duration)
                t = np.linspace(0, duration, sample_count, endpoint=False)
                tone = np.sin(2 * np.pi * frequency * t)
                fade_count = max(1, int(sample_count * 0.25))
                envelope = np.ones(sample_count)
                envelope[:fade_count] = np.linspace(0, 1, fade_count)
                envelope[-fade_count:] = np.linspace(1, 0, fade_count)
                chunks.append(tone * envelope)
                chunks.append(np.zeros(int(sample_rate * gap_seconds)))
            audio = np.concatenate(chunks)
            audio_int16 = (audio * 0.5 * 32767).astype(np.int16)

            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_int16.tobytes())
            winsound.PlaySound(buffer.getvalue(), winsound.SND_MEMORY)
        except Exception as error:
            print(f"Could not play detection chime: {error}")

    def setup_voice_assistant(self):
        if not VOICE_ENABLED:
            return
        if sr is None:
            print(
                "Voice assistant unavailable: pip install SpeechRecognition "
                "PyAudio to enable it."
            )
            return
        try:
            self.voice_recognizer = sr.Recognizer()
            # Stop listening sooner after you finish talking (default 0.8s)
            # and require a real jump above the noise floor before treating
            # something as speech at all — cuts latency and false triggers
            # from mall background noise, without pretending this is real
            # noise cancellation.
            self.voice_recognizer.pause_threshold = 0.5
            self.voice_recognizer.dynamic_energy_threshold = True
            self.microphone = sr.Microphone()
            with self.microphone as source:
                self.voice_recognizer.adjust_for_ambient_noise(source, duration=0.5)
            self.voice_recognizer.energy_threshold = max(
                self.voice_recognizer.energy_threshold, 300
            )
            print(
                "Voice assistant ready. It will ask 'what do you have?' "
                "whenever the camera can't identify an item."
            )
        except Exception as error:
            print(f"Voice assistant not started: {error}")
            self.voice_recognizer = None
            self.microphone = None

    @staticmethod
    def language_by_code(code):
        return next((lang for lang in SUPPORTED_LANGUAGES if lang["code"] == code), None)

    def listen_once(self):
        if not VOICE_ENABLED:
            return None, None
        """Record one answer, then try recognizing it in each supported
        language until one succeeds. Returns (text, language_code) or
        (None, None) if nothing was understood clearly enough to act on —
        a bad guess is worse than admitting it didn't catch it."""

        try:
            with self.microphone as source:
                # Re-checks the noise floor right now, not just at startup —
                # a mall's background level drifts over the day. Kept brief
                # so it doesn't add noticeable delay before it starts
                # listening for real.
                self.voice_recognizer.adjust_for_ambient_noise(source, duration=0.3)
                audio = self.voice_recognizer.listen(
                    source,
                    timeout=VOICE_LISTEN_TIMEOUT_SECONDS,
                    phrase_time_limit=VOICE_PHRASE_TIME_LIMIT_SECONDS,
                )
        except sr.WaitTimeoutError:
            print("Voice assistant: no response heard.")
            return None, None
        except Exception as error:
            print(f"Voice assistant could not capture audio: {error}")
            return None, None

        for lang in SUPPORTED_LANGUAGES:
            try:
                text = self.voice_recognizer.recognize_google(
                    audio, language=lang["speech"]
                )
            except sr.UnknownValueError:
                continue
            except sr.RequestError as error:
                print(f"Voice recognition request failed: {error}")
                continue
            # A one- or two-character transcript is almost always noise
            # misheard as a word, not a real answer — treat it the same as
            # not hearing anything rather than matching it to something.
            if text and len(text.strip()) >= 3:
                print(f"Voice heard ({lang['code']}): {text}")
                return text, lang["code"]
        return None, None

    @staticmethod
    def translate_to_english(text, source_lang):
        if source_lang == "en":
            return text
        try:
            url = (
                "https://translate.googleapis.com/translate_a/single"
                f"?client=gtx&sl={source_lang}&tl=en&dt=t&q={quote(text)}"
            )
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=2.0) as response:
                data = json.loads(response.read().decode("utf-8"))
            translated = "".join(segment[0] for segment in data[0])
            print(f"Translated '{text}' ({source_lang}) -> '{translated}'")
            return translated
        except Exception as error:
            print(f"Translation failed, using original text: {error}")
            return text

    def match_spoken_item(self, text):
        """Match a shopper's spoken description against the same item
        database the camera uses, via CLIP's text embedding space."""

        lowered = " ".join(text.strip().lower().split())
        if not lowered:
            return None
        try:
            query_feature = self.encode_text([lowered])
        except Exception as error:
            print(f"Could not encode voice query: {error}")
            return None
        query_feature = F.normalize(query_feature.mean(dim=0), dim=0)
        similarities = query_feature @ self.voice_features.T
        best_score, best_index = torch.max(similarities, dim=0)
        best_item = self.items[int(best_index)]
        if best_item.label in UNKNOWN_CAPTURE_EXCLUSIONS:
            return None

        candidates = [best_item.label] + list(best_item.aliases)
        lexical_match = False
        for candidate in candidates:
            candidate_norm = " ".join(candidate.lower().split())
            if candidate_norm in lowered or lowered in candidate_norm:
                lexical_match = True
                break
            if difflib.SequenceMatcher(None, lowered, candidate_norm).ratio() >= 0.84:
                lexical_match = True
                break

        if not lexical_match:
            return None

        if float(best_score) < VOICE_MATCH_MIN_SIMILARITY:
            return None
        return best_item

    def speak_fallback(self, lang_code):
        if not VOICE_ENABLED:
            return
        entry = self.language_by_code(lang_code) or self.language_by_code("en")
        self.speak(entry["fallback"], lang=entry["code"])

    def ask_voice_assistant(self, frame, ranked, image_feature, capture_key):
        if not VOICE_ENABLED:
            return
        # Always log the frame for dashboard review, regardless of whether
        # the assistant ends up asking a question this time.
        self.publish_unknown_snapshot(frame, ranked, image_feature, capture_key)

        now = time.monotonic()
        same_recent_query = (
            capture_key == self.last_voice_query_label
            and now - self.last_voice_query_at < VOICE_QUERY_COOLDOWN_SECONDS
        )
        if same_recent_query:
            return
        self.last_voice_query_at = now
        self.last_voice_query_label = capture_key

        if self.voice_recognizer is None or self.microphone is None:
            return

        for lang in SUPPORTED_LANGUAGES:
            self.speak_blocking(lang["prompt"], lang=lang["code"])

        time.sleep(0.25)
        transcript, heard_language = self.listen_once()
        if not transcript:
            self.speak_fallback("en")
            return

        english_text = self.translate_to_english(transcript, heard_language)
        matched_item = self.match_spoken_item(english_text)
        if matched_item is None:
            print(f"Voice assistant heard '{transcript}' but found no confident match.")
            self.speak_fallback(heard_language)
            return

        print(f"Voice assistant matched '{transcript}' -> {matched_item.label}")
        self.stable_prediction.clear()
        self.current_perception_verb = "sounds"
        self.current_label = matched_item.label
        self.current_bin = matched_item.bin_type
        self.current_similarity = 1.0
        self.current_margin = 1.0
        self.current_state = "FINAL"
        self.current_command = self.bin_to_command(matched_item.bin_type)
        self.current_wet, self.current_wet_confidence = self.classify_wetness(
            image_feature,
            matched_item.label,
        )
        self.current_liquid, self.current_liquid_confidence = self.classify_liquid_content(
            image_feature,
            matched_item.label,
        )
        self.send_to_arduino(self.current_command)

    def _classify_async(self, frame):
        try:
            self.classify(frame)
        finally:
            self.classify_busy = False

    def classify(self, frame):
        self.current_perception_verb = "looks"
        if self.human_face_present(frame):
            self.stable_prediction.clear()
            self.current_gate_hint = "show the item, not your face"
            self.current_label = "show the item, not your face"
            self.current_bin = "UNKNOWN"
            self.current_similarity = 0.0
            self.current_margin = 0.0
            self.current_state = "WAITING"
            self.current_command = "U"
            self.current_top = []
            self.current_wet = False
            self.current_wet_confidence = 0.0
            self.current_liquid = False
            self.current_liquid_confidence = 0.0
            print("WAITING: face detected; no classification yet")
            return

        distance_ok, distance_hint = self.object_within_distance_gate(frame)
        if not distance_ok:
            self.stable_prediction.clear()
            self.current_gate_hint = distance_hint
            self.current_label = distance_hint
            self.current_bin = "UNKNOWN"
            self.current_similarity = 0.0
            self.current_margin = 0.0
            self.current_state = "WAITING"
            self.current_command = "U"
            self.current_top = []
            self.current_wet = False
            self.current_wet_confidence = 0.0
            self.current_liquid = False
            self.current_liquid_confidence = 0.0
            print(f"WAITING: {distance_hint}; no classification yet")
            return

        self.current_gate_hint = ""
        ranked, image_feature = self.rank_frame(frame)
        self.current_top = ranked[:3]
        best_item, best_score = ranked[0]
        margin = best_score - ranked[1][1]
        conflict = self.contamination_conflict(ranked)
        candidate_key = f"{best_item.label}|{best_item.bin_type}"
        now = time.monotonic()
        if candidate_key != self.timer_candidate_key:
            self.timer_candidate_key = candidate_key
            self.timer_started_at = now
            self.timer_frozen_elapsed = None

        print("\nTop guesses:")
        print(f"{'Label':38s} | {'Bin':10s} | {'Cosine':7s}")
        print("-" * 64)
        for item, score in ranked[:5]:
            print(f"{item.label:38s} | {item.bin_type:10s} | {score:7.3f}")

        accepted = (
            best_score >= MIN_COSINE_SIMILARITY
            and margin >= MIN_WINNING_MARGIN
            and conflict is None
        )

        if not accepted:
            self.stable_prediction.clear()
            self.current_label = (
                "possible contamination"
                if conflict is not None
                else "uncertain object"
            )
            self.current_bin = "UNKNOWN"
            self.current_similarity = best_score
            self.current_margin = margin
            self.current_state = "UNKNOWN"
            self.current_command = "U"
            reason = (
                f"conflicts with {conflict.label}"
                if conflict is not None
                else "score or margin below threshold"
            )
            print(f"UNKNOWN: {reason}; Arduino U")
            is_new_capture = False
            if conflict is None and best_item.label not in UNKNOWN_CAPTURE_EXCLUSIONS and ranked:
                top_labels = {
                    item.label
                    for item, _ in ranked[:2]
                }
                human_like_labels = {
                    "empty background",
                    "human hand or person",
                    "human face or person",
                }
                if top_labels.isdisjoint(human_like_labels):
                    is_new_capture = self.publish_unknown_snapshot(
                        frame,
                        ranked,
                        image_feature,
                        best_item.label,
                    )
                    self.ask_voice_assistant(
                        frame,
                        ranked,
                        image_feature,
                        best_item.label,
                    )
            if is_new_capture:
                print("UNKNOWN snapshot sent to dashboard.")
            self.send_to_arduino("U")
            return

        stable_item, stable_score, is_stable = self.stable_prediction.add(
            best_item,
            best_score,
        )
        self.current_label = stable_item.label
        self.current_bin = stable_item.bin_type
        self.current_similarity = stable_score
        self.current_margin = margin

        if is_stable:
            self.current_state = "FINAL"
            self.current_wet, self.current_wet_confidence = self.classify_wetness(
                image_feature,
                stable_item.label,
            )
            self.current_liquid, self.current_liquid_confidence = self.classify_liquid_content(
                image_feature,
                stable_item.label,
            )
            routed_bin = stable_item.bin_type
            if self.current_liquid and self.should_treat_as_liquid_contamination(stable_item.label):
                routed_bin = "GARBAGE"
                self.current_gate_hint = "liquid inside detected"
            self.current_bin = routed_bin
            self.current_command = self.bin_to_command(routed_bin)
            if self.timer_started_at is not None and self.timer_frozen_elapsed is None:
                self.timer_frozen_elapsed = now - self.timer_started_at
                print(
                    f"TIMING: camera decision -> servo command in {self.timer_frozen_elapsed:.2f}s"
                )
            if routed_bin == "GARBAGE" and self.current_liquid:
                self.current_gate_hint = "liquid inside detected"
            self.send_to_arduino(self.current_command)
        else:
            self.current_state = "CHECKING"
            self.current_command = "U"
            self.current_liquid = False
            self.current_liquid_confidence = 0.0

        wet_label = "WET" if self.current_wet else "dry"
        print(
            f"{self.current_state}: {self.current_label} -> "
            f"{self.current_bin} | cosine {self.current_similarity:.3f} | "
            f"margin {margin:.3f} | {wet_label} "
            f"({self.current_wet_confidence:.2f}) | Arduino {self.current_command}"
        )
        if (
            self.current_state == "FINAL"
            and self.current_bin == "UNKNOWN"
            and self.current_label not in UNKNOWN_CAPTURE_EXCLUSIONS
        ):
            is_new_capture = self.publish_unknown_snapshot(
                frame,
                ranked,
                image_feature,
                self.current_label,
            )
            if is_new_capture:
                self.speak(
                    f"That {self.current_perception_verb} like a "
                    f"{self.current_label}. Please put it in the unknown box.",
                    lang="en",
                )
            self.send_to_arduino(self.current_command)

    def _classifier_worker(self):
        while True:
            frame = None
            with self.latest_frame_lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame.copy()
            if frame is not None:
                try:
                    self.classify(frame)
                except Exception as error:
                    print(f"Classifier worker error: {error}")
            time.sleep(max(0.01, self.classify_interval_seconds))

    def _dashboard_worker(self):
        while True:
            endpoint, payload = self.dashboard_queue.get()
            try:
                self.post_dashboard(endpoint, payload)
            except Exception as error:
                print(f"Dashboard worker error: {error}")

    def queue_dashboard_post(self, endpoint, payload):
        try:
            self.dashboard_queue.put_nowait((endpoint, payload))
        except queue.Full:
            try:
                self.dashboard_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.dashboard_queue.put_nowait((endpoint, payload))
            except queue.Full:
                pass

    def run(self):
        if not self.cap.isOpened():
            print("Error: Could not open webcam.")
            return

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Warning: webcam frame failed; retrying...")
                recovered = False
                for _ in range(3):
                    time.sleep(0.2)
                    ret, frame = self.cap.read()
                    if ret:
                        recovered = True
                        break
                if not recovered:
                    print("Error: webcam failed after three retries.")
                    break

            self.frame_count += 1
            with self.latest_frame_lock:
                self.latest_frame = frame.copy()
            self.read_arduino_messages()

            self.draw_ui(frame)
            cv2.imshow("Binlytic AI", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.cap.release()
        cv2.destroyAllWindows()

    def connect_arduino(self, port):
        try:
            self.arduino = serial.Serial(port, 9600, timeout=0)
            # ESP32 keeps servo signals off for 3 seconds, then homes the flaps.
            time.sleep(4.5)
            print(f"Arduino connected on {port}.")
        except Exception as error:
            self.arduino = None
            print(f"Arduino not connected on {port}: {error}")
            print("Program will still run without Arduino output.")

    def send_to_arduino(self, command):
        print(f"ESP32 OUTPUT CHANGED: {command}")
        send_started_at = time.monotonic()
        servo_latency_seconds = None
        if self.arduino is not None:
            try:
                self.arduino.write(command.encode())
                self.arduino.flush()
                servo_latency_seconds = time.monotonic() - send_started_at
                if (
                    command in {"R", "C", "G", "E"}
                    and self.current_state == "FINAL"
                ):
                    self.hardware_cycle_active = command in {"R", "C", "G"}
                    if self.current_perception_verb == "sounds":
                        self.speak(
                            f"That sounds like a {self.current_label}. "
                            f"Opening the "
                            f"{BIN_FRIENDLY_NAMES.get(self.current_bin, self.current_bin.lower())} "
                            f"bin for you.",
                            lang="en",
                        )
                    self.queue_dashboard_post(
                        "/api/classifications",
                        {
                            "bin_id": TRASHCAN_ID,
                            "label": self.current_label,
                            "destination": self.current_bin,
                            "confidence": self.current_s\imilarity,
                            "wet": self.current_wet or self.current_liquid,
                            "liquid_inside": self.current_liquid,
                            "liquid_inside_confidence": self.current_liquid_confidence,
                            "servo_latency_seconds": servo_latency_seconds,
                        },
                    )
                self.hardware_cycle_active = command in {"R", "C", "G"}
            except Exception as error:
                print(f"Could not send to Arduino: {error}")
                self.arduino = None
        else:
            print("Arduino not connected; command ignored.")
        self.last_sent_command = command

    def read_arduino_messages(self):
        """Forward confirmed entry-sensor events to the dashboard."""

        if self.arduino is None:
            return

        try:
            while self.arduino.in_waiting:
                message = self.arduino.readline().decode(
                    "utf-8",
                    errors="replace",
                ).strip()
                if not message:
                    continue

                print(f"ESP32: {message}")
                parts = [part.strip() for part in message.split(",")]
                if parts[0].upper() == "OBJECT" and len(parts) >= 3:
                    self.hardware_cycle_active = False
                    self.speak(
                        f"Thank you! Your item is in the "
                        f"{BIN_FRIENDLY_NAMES.get(parts[1].upper(), parts[1].lower())} bin.",
                        lang="en",
                    )
                    self.post_dashboard(
                        "/api/detections",
                        {
                            "bin_id": TRASHCAN_ID,
                            "destination": parts[1].upper(),
                            "distance_cm": float(parts[2]),
                        },
                    )
                elif parts[0].upper() == "TIMER" and len(parts) >= 2:
                    self.hardware_cycle_active = False
                    self.speak(
                        f"Thank you! Your item is in the "
                        f"{BIN_FRIENDLY_NAMES.get(parts[1].upper(), parts[1].lower())} bin.",
                        lang="en",
                    )
                    self.post_dashboard(
                        "/api/timer-confirmations",
                        {
                            "bin_id": TRASHCAN_ID,
                            "destination": parts[1].upper(),
                        },
                    )
                elif parts[0].upper() == "TIMEOUT" and len(parts) >= 2:
                    self.hardware_cycle_active = False
                    self.speak(
                        "Please make sure your item goes all the way into "
                        "the bin. Feel free to try again.",
                        lang="en",
                    )
                    self.publish_timeout_snapshot(parts[1].upper())
                    print(
                        f"{parts[1].upper()} route closed after "
                        "7 seconds without ultrasonic confirmation."
                    )
        except (OSError, ValueError, serial.SerialException) as error:
            print(f"Could not read ESP32 message: {error}")

    def publish_unknown_snapshot(
        self,
        frame,
        ranked,
        image_feature,
        capture_key,
    ):
        now = time.monotonic()
        same_recent_object = (
            capture_key == self.last_unknown_capture_label
            and now - self.last_unknown_capture_at
            < UNKNOWN_CAPTURE_COOLDOWN_SECONDS
        )
        if same_recent_object:
            return False

        crop = self.crop_regions(frame)[0]
        encoded, jpeg = cv2.imencode(
            ".jpg",
            crop,
            [cv2.IMWRITE_JPEG_QUALITY, 82],
        )
        if not encoded:
            print("Could not capture unknown-object image.")
            return False

        top_guesses = [
            {
                "label": item.label,
                "bin": item.bin_type,
                "score": round(score, 4),
            }
            for item, score in ranked[:3]
        ]
        description = "Visually closest to " + ", ".join(
            guess["label"] for guess in top_guesses
        )
        result = self.post_dashboard(
            "/api/unknowns",
            {
                "bin_id": TRASHCAN_ID,
                "confidence": ranked[0][1],
                "image_base64": base64.b64encode(jpeg).decode("ascii"),
                "embedding": [
                    round(value, 6)
                    for value in image_feature.detach().cpu().tolist()
                ],
                "top_guesses": top_guesses,
                "description": description,
            },
            timeout_seconds=2.5,
        )
        self.last_unknown_capture_at = now
        self.last_unknown_capture_label = capture_key
        if result and result.get("learning_status") == "auto-learned":
            self.load_learned_references(force=True)
        print("UNKNOWN OBJECT snapshot sent to dashboard.")
        return True

    def publish_timeout_snapshot(self, destination):
        with self.latest_frame_lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
        if frame is None:
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                "TIMEOUT CAPTURE",
                (32, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (255, 255, 255),
                2,
            )

        crops = self.crop_regions(frame)
        crop = crops[0] if crops else frame
        encoded, jpeg = cv2.imencode(
            ".jpg",
            crop,
            [cv2.IMWRITE_JPEG_QUALITY, 82],
        )
        if not encoded:
            placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                placeholder,
                "TIMEOUT CAPTURE",
                (32, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (255, 255, 255),
                2,
            )
            encoded, jpeg = cv2.imencode(
                ".jpg",
                placeholder,
                [cv2.IMWRITE_JPEG_QUALITY, 82],
            )
            if not encoded:
                print("Could not capture timeout snapshot.")
                return False

        top_guesses = [
            {
                "label": item.label,
                "bin": item.bin_type,
                "score": round(score, 4),
            }
            for item, score in self.current_top[:3]
        ]
        description = (
            f"Timed out before ultrasonic confirmation for {self.current_label}."
        )
        result = self.post_dashboard(
            "/api/timeouts",
            {
                "bin_id": TRASHCAN_ID,
                "label": self.current_label,
                "destination": destination,
                "confidence": self.current_similarity,
                "image_base64": base64.b64encode(jpeg).decode("ascii"),
                "top_guesses": top_guesses,
                "description": description,
            },
            timeout_seconds=2.5,
        )
        if result:
            print("TIMEOUT snapshot sent to dashboard.")
        return True

    @staticmethod
    def post_dashboard(path, payload, timeout_seconds=0.5):
        request = Request(
            f"{DASHBOARD_API}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                body = response.read()
                return json.loads(body) if body else {}
        except (OSError, URLError) as error:
            print(f"Dashboard update failed: {error}")
            return None

    @staticmethod
    def bin_to_command(bin_type):
        return {
            "RECYCLING": "R",
            "COMPOST": "C",
            "GARBAGE": "G",
            "E-WASTE": "E",
        }.get(bin_type, "U")

    def draw_ui(self, frame):
        height, width = frame.shape[:2]
        x1, y1 = int(width * 0.22), int(height * 0.16)
        x2, y2 = int(width * 0.78), int(height * 0.72)
        color = self.get_color(self.current_bin)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        cv2.putText(
            frame,
            "WasteVision AI - Broad Classes",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
        )

        panel_height = 150
        cv2.rectangle(
            frame,
            (0, height - panel_height),
            (width, height),
            (0, 0, 0),
            -1,
        )
        title_text = f"{self.current_label.upper()} -> {self.current_bin}"
        if self.current_state == "WAITING":
            title_text = "HOLD ITEM 10-20 CM -> WAITING"
        cv2.putText(
            frame,
            title_text,
            (18, height - 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
        )
        cv2.putText(
            frame,
            f"Cosine {self.current_similarity:.3f} | "
            f"margin {self.current_margin:.3f} | Arduino {self.current_command} | "
            f"Servo {self.current_timer_text()}",
            (18, height - 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
        )
        if self.current_state == "WAITING" and self.current_gate_hint:
            cv2.putText(
                frame,
                self.current_gate_hint,
                (18, height - 74),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (180, 220, 255),
                1,
            )

        for rank, (item, score) in enumerate(self.current_top[:3], start=1):
            text = f"{rank}. {item.label[:27]} [{item.bin_type}] {score:.3f}"
            cv2.putText(
                frame,
                text,
                (18, height - 92 + rank * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (220, 220, 220),
                1,
            )

        cv2.putText(
            frame,
            f"{RULE_PROFILE} | one item only | Q quit",
            (18, height - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (220, 220, 220),
            1,
        )

    @staticmethod
    def get_color(bin_type):
        return {
            "RECYCLING": (255, 180, 0),
            "COMPOST": (0, 200, 0),
            "GARBAGE": (0, 0, 255),
            "E-WASTE": (180, 80, 255),
            "UNKNOWN": (0, 255, 255),
        }.get(bin_type, (0, 255, 255))

    def current_timer_text(self):
        if self.timer_frozen_elapsed is not None:
            return f"Opened in {self.timer_frozen_elapsed:.2f}s"
        if self.timer_started_at is None:
            return "0.00s"
        return f"{time.monotonic() - self.timer_started_at:.2f}s"


if __name__ == "__main__":
    WasteVisionAI().run()
