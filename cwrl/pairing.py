"""Match treatment and control conditions across plates."""
from collections import Counter

PLATES = ("plate6", "plate14")
CONTROL = "DMSO_TF"


def paired_keys(counts, min_cells):
    per_plate = []
    audit = {}
    for plate in PLATES:
        treated = {key[1:] for key, count in counts.items()
                   if key[0] == plate and key[1] != CONTROL and count >= min_cells}
        controls = {key[3] for key, count in counts.items()
                    if key[:3] == (plate, CONTROL, 0.0) and count >= min_cells}
        matched = {key for key in treated if key[2] in controls}
        audit[plate] = dict(treated_conditions=len(treated), control_lines=len(controls),
                            matched_conditions=len(matched),
                            missing_control_conditions=len(treated - matched))
        per_plate.append(matched)
    shared = per_plate[0] & per_plate[1]
    sizes = Counter(key[:2] for key in shared)
    usable = sorted(key for key in shared if sizes[key[:2]] >= 2)
    audit.update(shared_conditions=len(shared), multi_line_conditions=len(usable),
                 shared_drug_doses=len(sizes))
    return usable, audit
