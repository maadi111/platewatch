"""Classifier class -> (make, model family, body type) for the 94 classes of the
Pakistani Cars Dataset (fhsabf/pakistani-cars-dataset).

The classifier predicts generation-level classes (Honda_City_5). A registration
record only says "Honda City", so classes are grouped into model families and
all comparisons happen at family level.
"""
from __future__ import annotations

import json
from pathlib import Path

_G = "Generic"
CLASSES: dict[str, tuple[str, str, str]] = {
    "2-Axel_Truck": (_G, "2-Axle Truck", "truck"),
    "3-Axel_Truck": (_G, "3-Axle Truck", "truck"),
    "Articulated_Truck": (_G, "Articulated Truck", "truck"),
    "Oil_Tanker": (_G, "Oil Tanker", "truck"),
    "Water_Tanker": (_G, "Water Tanker", "truck"),
    "Tractor": (_G, "Tractor", "tractor"),
    "Tractor_Bowser": (_G, "Tractor Bowser", "tractor"),
    "Bus": (_G, "Bus", "bus"),
    "Karachi_Bus": (_G, "Karachi Bus", "bus"),
    "Coaster_Bus": ("Toyota", "Toyota Coaster", "bus"),
    "Wagon_Minibus": ("Toyota", "Toyota Hiace", "van"),
    "Bicycle": (_G, "Bicycle", "non_motor"),
    "Donkey_Cart": (_G, "Donkey Cart", "non_motor"),
    "Bike": (_G, "Motorcycle", "motorcycle"),
    "Bike-Heavy": (_G, "Heavy Bike", "motorcycle"),
    "Rickshaw": (_G, "Rickshaw", "rickshaw"),
    "Rickshaw_Qingqi": (_G, "Qingqi Rickshaw", "rickshaw"),
    "Audi": ("Audi", "Audi", "sedan"),
    "BMW": ("BMW", "BMW", "sedan"),
    "Mercedes": ("Mercedes", "Mercedes", "sedan"),
    "Lexus": ("Lexus", "Lexus", "suv"),
    "DFSK_Glory": ("DFSK", "DFSK Glory", "suv"),
    "Daewoo_Racer": ("Daewoo", "Daewoo Racer", "sedan"),
    "Daihatsu_Charade": ("Daihatsu", "Daihatsu Charade", "hatchback"),
    "Daihatsu_Cuore": ("Daihatsu", "Daihatsu Cuore", "hatchback"),
    "Daihatsu_Hijet": ("Daihatsu", "Daihatsu Hijet", "van"),
    "Daihatsu_Mira": ("Daihatsu", "Daihatsu Mira", "hatchback"),
    "Daihatsu_Move": ("Daihatsu", "Daihatsu Move", "hatchback"),
    "FAW_V2": ("FAW", "FAW V2", "hatchback"),
    "Honda_Accord": ("Honda", "Honda Accord", "sedan"),
    "Honda_BR-V_5": ("Honda", "Honda BR-V", "suv"),
    "Honda_CR-V": ("Honda", "Honda CR-V", "suv"),
    "Honda_City_3": ("Honda", "Honda City", "sedan"),
    "Honda_City_4": ("Honda", "Honda City", "sedan"),
    "Honda_City_5": ("Honda", "Honda City", "sedan"),
    "Honda_City_6": ("Honda", "Honda City", "sedan"),
    "Honda_Civic_10": ("Honda", "Honda Civic", "sedan"),
    "Honda_Civic_5_6": ("Honda", "Honda Civic", "sedan"),
    "Honda_Civic_7": ("Honda", "Honda Civic", "sedan"),
    "Honda_Civic_8": ("Honda", "Honda Civic", "sedan"),
    "Honda_Civic_9": ("Honda", "Honda Civic", "sedan"),
    "Honda_Fit": ("Honda", "Honda Fit", "hatchback"),
    "Honda_N-Box": ("Honda", "Honda N-Box", "hatchback"),
    "Honda_N-Wagon": ("Honda", "Honda N-Wagon", "hatchback"),
    "Honda_Vezel": ("Honda", "Honda Vezel", "suv"),
    "Hyundai_Tucson": ("Hyundai", "Hyundai Tucson", "suv"),
    "Kia_Picanto": ("Kia", "Kia Picanto", "hatchback"),
    "Kia_Sportage": ("Kia", "Kia Sportage", "suv"),
    "Mazda_Carol": ("Mazda", "Mazda Carol", "hatchback"),
    "Mitsubish_Pajero": ("Mitsubishi", "Mitsubishi Pajero", "suv"),
    "Mitsubish_eK": ("Mitsubishi", "Mitsubishi eK", "hatchback"),
    "Mitsubishi_Lancer": ("Mitsubishi", "Mitsubishi Lancer", "sedan"),
    "Nissan_Dayz": ("Nissan", "Nissan Dayz", "hatchback"),
    "Nissan_Juke": ("Nissan", "Nissan Juke", "suv"),
    "Nissan_Sunny": ("Nissan", "Nissan Sunny", "sedan"),
    "Prince_Pearl": ("Prince", "Prince Pearl", "hatchback"),
    "Suzuki_APV": ("Suzuki", "Suzuki APV", "van"),
    "Suzuki_Alto_5": ("Suzuki", "Suzuki Alto", "hatchback"),
    "Suzuki_Alto_6": ("Suzuki", "Suzuki Alto", "hatchback"),
    "Suzuki_Alto_7": ("Suzuki", "Suzuki Alto", "hatchback"),
    "Suzuki_Alto_8": ("Suzuki", "Suzuki Alto", "hatchback"),
    "Suzuki_Baleno_Liana": ("Suzuki", "Suzuki Baleno/Liana", "sedan"),
    "Suzuki_Bolan_Cargo_Van": ("Suzuki", "Suzuki Bolan", "van"),
    "Suzuki_Ciaz": ("Suzuki", "Suzuki Ciaz", "sedan"),
    "Suzuki_Cultus_2": ("Suzuki", "Suzuki Cultus", "hatchback"),
    "Suzuki_Cultus_4": ("Suzuki", "Suzuki Cultus", "hatchback"),
    "Suzuki_Every": ("Suzuki", "Suzuki Every", "van"),
    "Suzuki_FX": ("Suzuki", "Suzuki FX", "hatchback"),
    "Suzuki_Hustler": ("Suzuki", "Suzuki Hustler", "hatchback"),
    "Suzuki_Khyber": ("Suzuki", "Suzuki Khyber", "hatchback"),
    "Suzuki_Margalla": ("Suzuki", "Suzuki Margalla", "sedan"),
    "Suzuki_Mehran": ("Suzuki", "Suzuki Mehran", "hatchback"),
    "Suzuki_Potohar_Jimny": ("Suzuki", "Suzuki Potohar/Jimny", "suv"),
    "Suzuki_Ravi_Pickup": ("Suzuki", "Suzuki Ravi", "pickup"),
    "Suzuki_Swift_2": ("Suzuki", "Suzuki Swift", "hatchback"),
    "Suzuki_Vitara": ("Suzuki", "Suzuki Vitara", "suv"),
    "Suzuki_WagonR": ("Suzuki", "Suzuki Wagon R", "hatchback"),
    "Toyota_Aqua": ("Toyota", "Toyota Aqua", "hatchback"),
    "Toyota_Axio": ("Toyota", "Toyota Axio", "sedan"),
    "Toyota_Camry": ("Toyota", "Toyota Camry", "sedan"),
    "Toyota_Corolla_10": ("Toyota", "Toyota Corolla", "sedan"),
    "Toyota_Corolla_11": ("Toyota", "Toyota Corolla", "sedan"),
    "Toyota_Corolla_6": ("Toyota", "Toyota Corolla", "sedan"),
    "Toyota_Corolla_7": ("Toyota", "Toyota Corolla", "sedan"),
    "Toyota_Corolla_9": ("Toyota", "Toyota Corolla", "sedan"),
    "Toyota_Fielder": ("Toyota", "Toyota Fielder", "wagon"),
    "Toyota_Fortuner": ("Toyota", "Toyota Fortuner", "suv"),
    "Toyota_Hilux": ("Toyota", "Toyota Hilux", "pickup"),
    "Toyota_Land_Cruiser_VX_GX-R": ("Toyota", "Toyota Land Cruiser", "suv"),
    "Toyota_Passo": ("Toyota", "Toyota Passo", "hatchback"),
    "Toyota_Premio": ("Toyota", "Toyota Premio", "sedan"),
    "Toyota_Prius": ("Toyota", "Toyota Prius", "sedan"),
    "Toyota_Vitz": ("Toyota", "Toyota Vitz", "hatchback"),
    "United_Bravo": ("United", "United Bravo", "hatchback"),
}

# Coarse groups: a disagreement ACROSS groups (car vs truck) is strong evidence;
# within a group (hatchback vs sedan) it is the classifier's normal kind of error.
GROUP_OF_BODY = {
    "hatchback": "car", "sedan": "car", "suv": "car", "wagon": "car",
    "van": "light_commercial", "pickup": "light_commercial",
    "truck": "heavy", "bus": "heavy", "tractor": "heavy",
    "motorcycle": "two_three_wheeler", "rickshaw": "two_three_wheeler",
    "non_motor": "non_motor",
}
UNREGISTERED_BODIES = {"non_motor"}

FAMILIES: dict[str, tuple[str, str]] = {fam: (make, body) for make, fam, body in CLASSES.values()}

COLOUR_GROUPS = [
    {"white", "silver", "grey"},
    {"black", "grey", "blue"},
    {"red", "maroon"},
    {"green"},
    {"yellow", "gold", "beige"},
]

_CONF_PATH = Path(__file__).with_name("confusable.json")
CONFUSABLE: dict[str, list[str]] = json.loads(_CONF_PATH.read_text()) if _CONF_PATH.exists() else {}


def family_of(cls: str) -> str:
    """Model family of a classifier class; unknown names are their own family."""
    return CLASSES[cls][1] if cls in CLASSES else cls


def make_of_family(family: str) -> str | None:
    return FAMILIES.get(family, (None, None))[0]


def body_of_family(family: str) -> str | None:
    return FAMILIES.get(family, (None, None))[1]


def group_of_family(family: str) -> str | None:
    return GROUP_OF_BODY.get(body_of_family(family) or "")


def confusable(registered_family: str, seen_family: str) -> bool:
    """True if the classifier is known to mistake the registered family for the seen one."""
    return seen_family in CONFUSABLE.get(registered_family, [])


def colours_compatible(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    return a == b or any(a in g and b in g for g in COLOUR_GROUPS)
