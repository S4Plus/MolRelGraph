from dataclasses import dataclass

from ..constants import ADDITIONAL_RELATION_TO_FILE_KEYS
from .complete_similarity_2d import generate_complete_similarity_2d_batch, generate_complete_similarity_2d_incremental
from .complete_similarity_3d import generate_complete_similarity_3d_batch, generate_complete_similarity_3d_incremental
from .formula_isomer import generate_formula_isomer_batch, generate_formula_isomer_incremental
from .functional_group import generate_functional_group_batch, generate_functional_group_incremental
from .reaction_template import generate_reaction_template_batch, generate_reaction_template_incremental
from .scaffold import generate_scaffold_batch, generate_scaffold_incremental
from .similarity_2d import generate_similarity_2d_batch, generate_similarity_2d_incremental
from .similarity_3d import generate_similarity_3d_batch, generate_similarity_3d_incremental
from .substructure import generate_substructure_batch, generate_substructure_incremental


@dataclass(frozen=True)
class EdgeGenerator:
    name: str
    file_keys: list
    batch_fn: object
    incremental_fn: object


EDGE_REGISTRY = {
    "scaffold": EdgeGenerator(
        name="scaffold",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["scaffold"],
        batch_fn=generate_scaffold_batch,
        incremental_fn=generate_scaffold_incremental,
    ),
    "functional_group": EdgeGenerator(
        name="functional_group",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["functional_group"],
        batch_fn=generate_functional_group_batch,
        incremental_fn=generate_functional_group_incremental,
    ),
    "formula_isomer": EdgeGenerator(
        name="formula_isomer",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["formula_isomer"],
        batch_fn=generate_formula_isomer_batch,
        incremental_fn=generate_formula_isomer_incremental,
    ),
    "substructure": EdgeGenerator(
        name="substructure",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["substructure"],
        batch_fn=generate_substructure_batch,
        incremental_fn=generate_substructure_incremental,
    ),
    "similarity": EdgeGenerator(
        name="similarity",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["similarity"],
        batch_fn=generate_similarity_2d_batch,
        incremental_fn=generate_similarity_2d_incremental,
    ),
    "similarity_3d": EdgeGenerator(
        name="similarity_3d",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["similarity_3d"],
        batch_fn=generate_similarity_3d_batch,
        incremental_fn=generate_similarity_3d_incremental,
    ),
    "complete_similarity": EdgeGenerator(
        name="complete_similarity",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["complete_similarity"],
        batch_fn=generate_complete_similarity_2d_batch,
        incremental_fn=generate_complete_similarity_2d_incremental,
    ),
    "complete_similarity_3d": EdgeGenerator(
        name="complete_similarity_3d",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["complete_similarity_3d"],
        batch_fn=generate_complete_similarity_3d_batch,
        incremental_fn=generate_complete_similarity_3d_incremental,
    ),
    "reaction_template": EdgeGenerator(
        name="reaction_template",
        file_keys=ADDITIONAL_RELATION_TO_FILE_KEYS["reaction_template"],
        batch_fn=generate_reaction_template_batch,
        incremental_fn=generate_reaction_template_incremental,
    ),
}
