from pathlib import Path

from src.services.default_contact import (
    DefaultContact,
    load_default_contact,
    with_default_contact,
)

STUDY_ADVISORY_URL = (
    "https://www.uni-trier.de/universitaet/fachbereiche-faecher/fachbereich-ii/faecher/"
    "computerlinguistik-und-digital-humanities/studium/studienangebot/studienberatung"
)


def test_the_project_data_sources_name_dr_simon_werner_as_default_contact():
    contact = load_default_contact(Path(__file__).resolve().parent.parent / "data_sources.yaml")
    assert contact == DefaultContact(name="Dr. Simon Werner", url=STUDY_ADVISORY_URL, label=contact.label)


def test_entry_is_found_by_its_category(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text(
        "sources:\n"
        "  - https://example.com/plain\n"
        "  - url: https://example.com/admission\n"
        "    category: admission\n"
        "  - url: https://example.com/advisor\n"
        "    category: Default Contact\n"
        "    contact_name: Dr. Jane Doe\n",
        encoding="utf-8",
    )
    assert load_default_contact(path) == DefaultContact(name="Dr. Jane Doe", url="https://example.com/advisor")


def test_entry_is_found_by_its_flag_and_keeps_its_own_category(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text(
        "sources:\n"
        "  - url: https://example.com/admission\n"
        "    category: admission\n"
        "  - url: https://example.com/advisor\n"
        "    category: contact\n"
        "    default_contact: true\n"
        "    contact_name: Dr. Jane Doe\n",
        encoding="utf-8",
    )
    assert load_default_contact(path) == DefaultContact(name="Dr. Jane Doe", url="https://example.com/advisor")


def test_no_entry_or_no_file_gives_none(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text("sources:\n  - url: https://example.com/a\n    category: admission\n", encoding="utf-8")
    assert load_default_contact(path) is None
    assert load_default_contact(tmp_path / "missing.yaml") is None


def test_contact_is_added_under_the_answer_once():
    contact = DefaultContact(name="Dr. Jane Doe", url="https://example.com/advisor")
    answer = with_default_contact("Not covered.", contact)
    assert answer == (
        "Not covered.\n\n"
        "For questions about your studies, you can contact the study advisor Dr. Jane Doe.\n"
        "Contact details: https://example.com/advisor"
    )
    assert with_default_contact(answer, contact) == answer
