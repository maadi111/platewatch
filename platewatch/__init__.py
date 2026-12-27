"""platewatch: a verification layer that checks a traffic-camera violation
before an e-challan is issued, to stop fines reaching the wrong owner."""

from .schemas import (  # noqa: F401
    Config,
    Decision,
    Outcome,
    PlateRead,
    Reason,
    RegistryRecord,
    Sighting,
    VehicleObservation,
)
from .decision import decide  # noqa: F401
from .registry import Registry  # noqa: F401
