from datetime import datetime, timedelta

import numpy as np

from platewatch import (Config, Outcome, PlateRead, Registry, RegistryRecord, Sighting,
                        VehicleObservation, decide)
from platewatch import mismatch as mm
from platewatch import spacetime
from platewatch.colour import dominant_colour
from platewatch.ocr_gate import vote
from platewatch.plates import normalise, variants

MEHRAN = RegistryRecord("ASF-613", "Suzuki", "Suzuki Mehran", "white", "hatchback", 2004)
COROLLA = RegistryRecord("ASF-618", "Toyota", "Toyota Corolla", "black", "sedan", 2015)
CAMS = {"A": (31.5204, 74.3587), "B": (31.4504, 74.2733)}  # ~11 km apart
T0 = datetime(2026, 12, 26, 9, 0)


def reg():
    return Registry([MEHRAN, COROLLA])


def sure(model, p=0.9, colour=None, cc=0.0):
    return VehicleObservation({model: p, "Honda_City_5": 1 - p}, colour, cc)


# --- plates ---------------------------------------------------------------
def test_normalise_formats():
    assert normalise("lea 1234") == ("LEA-1234", 0)
    assert normalise("ABC-123") == ("ABC-123", 0)
    assert normalise("LEB-19-1234") == ("LEB-191234", 0)
    assert normalise("A 1234") == ("A-1234", 0)


def test_normalise_fixes_lookalikes():
    assert normalise("LEA-12S4") == ("LEA-1254", 1)
    assert normalise("8AA-123")[0] == "BAA-123"


def test_normalise_rejects_garbage():
    assert normalise("") is None
    assert normalise("12345") is None
    assert normalise("ABCDEFGH") is None


def test_variants_flag_lookalikes():
    v = dict(variants("ASF-613"))
    assert v["ASF-618"] is True      # 3 <-> 8
    assert v["ASF-614"] is False


# --- OCR voting -----------------------------------------------------------
def test_vote_agreement_keeps_confidence():
    r = vote([("ASF613", 0.95), ("ASF-613", 0.93), ("asf 613", 0.97)])
    assert r.text == "ASF-613" and r.confidence > 0.9 and r.frames == 3


def test_vote_disagreement_lowers_confidence():
    r = vote([("ASF613", 0.9), ("ASF618", 0.9)])
    assert r.confidence < 0.5


def test_vote_nothing_readable():
    assert vote([("###", 0.9)]) is None


# --- attribute match ------------------------------------------------------
def test_match_consistent():
    assert mm.attribute_match(sure("Suzuki_Mehran"), MEHRAN).verdict == mm.CONSISTENT


def test_match_different_car_is_mismatch():
    assert mm.attribute_match(sure("Toyota_Corolla_10"), MEHRAN).verdict == mm.MISMATCH


def test_match_strong_mismatch_different_kind():
    obs = VehicleObservation({"3-Axel_Truck": 0.95, "2-Axel_Truck": 0.05})
    assert mm.attribute_match(obs, MEHRAN).verdict == mm.STRONG_MISMATCH


def test_generations_sum_into_family():
    obs = VehicleObservation({"Toyota_Corolla_10": 0.45, "Toyota_Corolla_11": 0.45, "Honda_City_5": 0.1})
    assert mm.attribute_match(obs, COROLLA).verdict == mm.CONSISTENT


def test_known_confusion_is_not_evidence():
    # the classifier often mistakes a Mehran for an FX, so seeing an FX proves nothing
    obs = VehicleObservation({"Suzuki_FX": 0.97, "Suzuki_Khyber": 0.03})
    assert mm.attribute_match(obs, MEHRAN).verdict == mm.UNCERTAIN


def test_match_same_body_mismatch():
    obs = VehicleObservation({"Suzuki_Alto_8": 0.9, "Suzuki_Cultus_4": 0.08, "Suzuki_Mehran": 0.02})
    assert mm.attribute_match(obs, MEHRAN).verdict == mm.MISMATCH


def test_match_unsure_classifier_never_contradicts():
    obs = VehicleObservation({"Toyota_Corolla_10": 0.4, "Honda_City_5": 0.35, "Honda_Civic_10": 0.25})
    assert mm.attribute_match(obs, MEHRAN).verdict == mm.UNCERTAIN


def test_colour_alone_does_not_change_verdict():
    r = mm.attribute_match(sure("Suzuki_Mehran", colour="red", cc=0.9), MEHRAN)
    assert r.verdict == mm.CONSISTENT and r.colour_conflict


# --- space-time -----------------------------------------------------------
def test_impossible_travel_flagged():
    old = Sighting("ASF-613", "A", T0)
    new = Sighting("ASF-613", "B", T0 + timedelta(minutes=2))
    c = spacetime.check(new, [old], CAMS)
    assert c and c.required_kmh > 120


def test_plausible_travel_not_flagged():
    old = Sighting("ASF-613", "A", T0)
    new = Sighting("ASF-613", "B", T0 + timedelta(minutes=30))
    assert spacetime.check(new, [old], CAMS) is None


def test_same_camera_ignored():
    old = Sighting("ASF-613", "A", T0)
    assert spacetime.check(Sighting("ASF-613", "A", T0), [old], CAMS) is None


# --- decisions ------------------------------------------------------------
def test_genuine_is_issued():
    d = decide(PlateRead("ASF-613", 0.95), sure("Suzuki_Mehran"), reg())
    assert d.outcome is Outcome.ISSUE


def test_low_confidence_goes_to_review():
    d = decide(PlateRead("ASF-613", 0.5), sure("Suzuki_Mehran"), reg())
    assert d.outcome is Outcome.REVIEW and d.reasons[0].code == "PLATE_LOW_CONFIDENCE"


def test_unreadable_goes_to_review():
    assert decide(None, sure("Suzuki_Mehran"), reg()).outcome is Outcome.REVIEW


def test_misread_points_to_right_plate():
    # A Corolla was read as ASF-613 (the Mehran). The real plate is ASF-618.
    d = decide(PlateRead("ASF-613", 0.95), sure("Toyota_Corolla_10"), reg())
    assert d.outcome is Outcome.REVIEW
    assert d.reasons[-1].code == "LIKELY_MISREAD" and d.candidate_plates == ["ASF-618"]


def test_cloned_plate_on_different_car_is_held():
    r = Registry([MEHRAN])
    d = decide(PlateRead("ASF-613", 0.95), sure("Toyota_Corolla_10"), r)
    assert d.outcome is Outcome.REVIEW and d.reasons[-1].code == "VEHICLE_MODEL_DIFFERS"


def test_plate_on_different_kind_of_vehicle_is_held():
    r = Registry([MEHRAN])
    obs = VehicleObservation({"Bus": 0.95, "Coaster_Bus": 0.05})
    d = decide(PlateRead("ASF-613", 0.95), obs, r)
    assert d.outcome is Outcome.HOLD and d.reasons[-1].code == "VEHICLE_MISMATCH"


def test_unregistered_plate_goes_to_review():
    d = decide(PlateRead("ZZZ-999", 0.95), sure("Toyota_Corolla_10"), reg())
    assert d.outcome is Outcome.REVIEW and d.reasons[0].code == "PLATE_NOT_REGISTERED"


def test_same_model_clone_caught_by_travel():
    hist = [Sighting("ASF-613", "A", T0)]
    d = decide(PlateRead("ASF-613", 0.95), sure("Suzuki_Mehran"), reg(),
               camera_id="B", timestamp=T0 + timedelta(minutes=1), history=hist, cameras=CAMS)
    assert d.outcome is Outcome.HOLD and d.reasons[0].code == "IMPOSSIBLE_TRAVEL"


def test_unsure_classifier_does_not_block():
    obs = VehicleObservation({"Toyota_Corolla_10": 0.4, "Honda_City_5": 0.35, "Honda_Civic_10": 0.25})
    d = decide(PlateRead("ASF-613", 0.95), obs, reg())
    assert d.outcome is Outcome.ISSUE and d.reasons[0].code == "VEHICLE_CHECK_INCONCLUSIVE"


def test_decision_serialises():
    d = decide(PlateRead("ASF-613", 0.95), sure("Suzuki_Mehran"), reg()).to_dict()
    assert d["outcome"] == "issue" and isinstance(d["reasons"], list)


# --- colour ---------------------------------------------------------------
def test_dominant_colour_solid_blocks():
    for rgb, name in [((250, 250, 250), "white"), ((10, 10, 10), "black"),
                      ((200, 20, 20), "red"), ((20, 40, 200), "blue")]:
        img = np.full((40, 60, 3), rgb, dtype=np.uint8)
        assert dominant_colour(img)[0] == name


def test_same_body_mismatch_goes_to_review_not_hold():
    r = Registry([MEHRAN])
    obs = VehicleObservation({"Suzuki_Alto_8": 0.9, "Suzuki_Cultus_4": 0.08, "Suzuki_Mehran": 0.02})
    d = decide(PlateRead("ASF-613", 0.95), obs, r)
    assert d.outcome is Outcome.REVIEW and d.reasons[-1].code == "VEHICLE_MODEL_DIFFERS"
