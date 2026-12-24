from ..constants import ADDITIONAL_RELATION_FILE_KEYS, ADDITIONAL_RELATION_TO_FILE_KEYS


def resolve_relation_file_keys(selected_additional_relations):
    if not selected_additional_relations:
        return list(ADDITIONAL_RELATION_FILE_KEYS)

    file_keys = []
    seen = set()
    for relation_name in selected_additional_relations:
        for file_key in ADDITIONAL_RELATION_TO_FILE_KEYS.get(relation_name, []):
            if file_key not in seen:
                seen.add(file_key)
                file_keys.append(file_key)
    return file_keys
