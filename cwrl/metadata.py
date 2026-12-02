"""Read official Tahoe sample annotations and drug fingerprints."""
import ast

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .pairing import CONTROL, PLATES

def plate_name(value):
    return "plate" + str(value).removeprefix("plate")


def read_samples(path):
    result, aliases = {}, {}
    for row in pq.read_table(path, columns=["sample", "plate", "drug", "drugname_drugconc"]).to_pylist():
        plate = plate_name(row["plate"])
        if plate not in PLATES:
            continue
        raw_drug = row["drug"]
        drug = raw_drug.strip()
        if drug != raw_drug:
            aliases[raw_drug] = drug
        parsed = ast.literal_eval(row["drugname_drugconc"])
        if len(parsed) != 1 or parsed[0][0].strip() != drug:
            raise ValueError(f"Unexpected treatment annotation for {row['sample']}: {parsed!r}")
        _, dose, unit = parsed[0]
        scale = {"uM": 1., "µM": 1., "nM": .001, "mM": 1000.}
        dose_um = round(float(dose) * scale[unit], 12)
        if not np.isfinite(dose_um) or (dose_um == 0 if drug != CONTROL else dose_um != 0) or dose_um < 0:
            raise ValueError(f"Unexpected dose for {row['sample']}")
        if row["sample"] in result:
            raise ValueError(f"Duplicate sample {row['sample']}")
        result[row["sample"]] = (plate, drug, dose_um)
    return result, aliases


def read_fingerprints(path):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    features = {}
    for row in pq.read_table(path, columns=["drug", "canonical_smiles"]).to_pylist():
        if row["drug"] == CONTROL:
            continue
        smiles = row["canonical_smiles"]
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if molecule is not None and molecule.GetNumAtoms():
            features[row["drug"]] = generator.GetFingerprintAsNumPy(molecule)
    return features
