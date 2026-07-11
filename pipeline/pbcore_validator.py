"""Validate generated PBCore XML against the official PBCore 2.1 XSD.

The schema (pipeline/data/pbcore-2.1.xsd) is the published PBCore 2.1 XML
Schema Definition. Validation requires lxml; when lxml is not installed the
validator reports "skipped" rather than failing, so the pipeline never blocks
on an optional dependency.
"""

from pathlib import Path

_PBCORE_XSD = Path(__file__).parent / "data" / "pbcore-2.1.xsd"

_schema_cache = None


def _get_schema():
    global _schema_cache
    if _schema_cache is None:
        from lxml import etree

        _schema_cache = etree.XMLSchema(etree.parse(str(_PBCORE_XSD)))
    return _schema_cache


def validate_pbcore(xml_bytes: bytes) -> tuple[bool | None, list[str]]:
    """Validate PBCore XML bytes against the official 2.1 schema.

    Returns (True, []) when valid, (False, [error messages]) when invalid,
    and (None, [reason]) when validation could not run (lxml missing).
    """
    try:
        from lxml import etree
    except ImportError:
        return None, ["lxml not installed — PBCore schema validation skipped"]

    try:
        doc = etree.fromstring(xml_bytes)
    except etree.XMLSyntaxError as exc:
        return False, [f"XML not well-formed: {exc}"]

    schema = _get_schema()
    if schema.validate(doc):
        return True, []
    return False, [str(e.message) for e in schema.error_log[:10]]
