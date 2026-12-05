"""Generic Bring-Your-Own-Source-Material DomainPack & multi-format corpus importer."""

from rediscover.domains.custom_collection.config import (
    LANGUAGE_PROFILES,
    CollectionConfig,
    list_custom_collections,
    load_collection_config,
    save_collection_config,
)
from rediscover.domains.custom_collection.pack import (
    CustomCollectionPack,
    ingest_custom_collection,
    ingest_inline_texts,
)
from rediscover.domains.custom_collection.parsers import (
    SUPPORTED_EXTENSIONS,
    discover_source_files,
    parse_source_file,
)
from rediscover.domains.custom_collection.starter_packs import (
    STARTER_PACK_CATALOG,
    import_starter_packs,
    materialize_starter_pack_dir,
)

__all__ = [
    "CollectionConfig",
    "CustomCollectionPack",
    "LANGUAGE_PROFILES",
    "STARTER_PACK_CATALOG",
    "SUPPORTED_EXTENSIONS",
    "discover_source_files",
    "import_starter_packs",
    "ingest_custom_collection",
    "ingest_inline_texts",
    "list_custom_collections",
    "load_collection_config",
    "materialize_starter_pack_dir",
    "parse_source_file",
    "save_collection_config",
]
