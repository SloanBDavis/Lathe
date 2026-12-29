"""Engineering materials, mass summaries and bills of materials."""

import csv
import io
import json
import math
from dataclasses import asdict, dataclass, fields
from typing import Any

from cad.kernel.protocol import Vec3


@dataclass(frozen=True)
class Material:
    name: str
    density_g_cm3: float
    color: Vec3 | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not 0 < self.density_g_cm3 < math.inf:
            raise ValueError("Material density must be finite and positive")

    @property
    def density_g_mm3(self) -> float:
        return self.density_g_cm3 * 1e-3


# Nominal densities in g/cm³. Colors are illustrative sRGB values.
AL_6061 = Material("Aluminum 6061", 2.70, (0.78, 0.80, 0.82))
AL_7075 = Material("Aluminum 7075", 2.81, (0.74, 0.76, 0.78))
STEEL_304 = Material("Stainless Steel 304", 8.00, (0.65, 0.68, 0.70))
STEEL_4140 = Material("Steel 4140", 7.85, (0.42, 0.45, 0.48))
TI_6AL4V = Material("Titanium Ti-6Al-4V", 4.43, (0.60, 0.60, 0.64))
BRASS_C360 = Material("Brass C360", 8.50, (0.85, 0.67, 0.28))
COPPER_C110 = Material("Copper C110", 8.96, (0.84, 0.48, 0.31))
DELRIN_POM = Material("Delrin POM", 1.41, (0.95, 0.95, 0.92))
NYLON_PA12 = Material("Nylon PA12", 1.01, (0.87, 0.85, 0.78))
ABS = Material("ABS", 1.04, (0.22, 0.22, 0.23))
PLA = Material("PLA", 1.24, (0.88, 0.88, 0.88))
PETG = Material("PETG", 1.27, (0.75, 0.85, 0.90))
TPU_95A = Material("TPU 95A", 1.21, (0.16, 0.16, 0.18))
CARBON_CF = Material("Carbon Fiber", 1.55, (0.12, 0.12, 0.14))
UNASSIGNED = Material("Unassigned", 1.0)

MATERIALS: dict[str, Material] = {
    "AL_6061": AL_6061,
    "AL_7075": AL_7075,
    "STEEL_304": STEEL_304,
    "STEEL_4140": STEEL_4140,
    "TI_6AL4V": TI_6AL4V,
    "BRASS_C360": BRASS_C360,
    "COPPER_C110": COPPER_C110,
    "DELRIN_POM": DELRIN_POM,
    "NYLON_PA12": NYLON_PA12,
    "ABS": ABS,
    "PLA": PLA,
    "PETG": PETG,
    "TPU_95A": TPU_95A,
    "CARBON_CF": CARBON_CF,
}
for _key, _material in list(MATERIALS.items()):
    MATERIALS[_key.lower()] = MATERIALS[_material.name] = _material


@dataclass(frozen=True)
class BodyMassSummary:
    name: str
    material: str
    volume_mm3: float
    mass_g: float
    center_of_mass: Vec3


@dataclass(frozen=True)
class AssemblyMassProperties:
    total_volume_mm3: float
    total_mass_g: float
    center_of_mass: Vec3
    inertia_tensor_g_mm2: tuple[Vec3, ...]
    bodies: tuple[BodyMassSummary, ...]


@dataclass(frozen=True)
class BomItem:
    part_key: str
    part_name: str
    quantity: int
    instance_names: tuple[str, ...]
    material: str
    unit_volume_mm3: float
    unit_mass_g: float
    total_mass_g: float
    bbox_size_mm: Vec3


@dataclass(frozen=True)
class BillOfMaterials:
    assembly_name: str
    total_parts: int
    unique_parts: int
    total_mass_g: float
    items: tuple[BomItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_csv(self) -> str:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=[f.name for f in fields(BomItem)])
        writer.writeheader()
        for item in self.items:
            row = asdict(item)
            for key in ("instance_names", "bbox_size_mm"):
                row[key] = json.dumps(row[key])
            writer.writerow(row)
        return output.getvalue()
